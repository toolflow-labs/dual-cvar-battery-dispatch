"""Compare nested, anytime solvers for the same physical MPC objective."""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from followup_mipspeed.energy_formulation import build_model
from followup_mipspeed.modes import full_score, solve_round
from pilot_work.recourse_pilot import DT, EFFICIENCY, EXPORT_PRICE, POWER, buy_tariff

GAP = 1e-4
ABS_GAP = 0.002
CAPACITY = 200.0
PEAK_STEPS = 8
PEAK_WEIGHT = 1.5
REPORT_TOLERANCE = 1e-5
NO_MODES = np.empty(0, dtype=np.int32)
METHODS = ("lp3", "repair", "screen", "strong", "warm")
ROLLING_METHOD = "shift"
REPAIR_BATCH = 3
REPAIR_ROUNDS = 3


@dataclass
class SolveReport:
    plan: np.ndarray
    objective: float
    lower: float
    elapsed: float
    solver_seconds: float
    status: str
    calls: int
    nodes: int
    modes: int
    initial_conflicts: int
    promoted: int
    budget: float
    before_repair: float
    lower_before_repair: float

    @property
    def tight(self):
        return self.objective - self.lower <= max(ABS_GAP, GAP * abs(self.objective)) + REPORT_TOLERANCE

    @property
    def relative_gap(self):
        return 100 * (self.objective - self.lower) / max(1., abs(self.objective))


@dataclass
class Model:
    lp: object
    changes: np.ndarray
    states: np.ndarray
    modes: np.ndarray


class DispatchSearch:
    def __init__(self, scenarios, timestamps, initial, capacity, time_limit):
        self.start = perf_counter()
        self.limit = time_limit
        self.scenarios = scenarios
        self.initial = initial
        self.capacity = capacity
        self.prices = buy_tariff(timestamps)
        if min(self.prices) < EXPORT_PRICE or EXPORT_PRICE <= 0:
            raise ValueError("Signed-energy model requires the archived nonnegative price spread")
        self.surplus = np.flatnonzero((scenarios < 0).any(axis=0))
        self.plan = np.zeros((len(self.prices), 3))
        self.plan[:, 2] = initial
        self.objective = self.evaluate(self.plan)
        self.lower = -np.inf
        self.duration = 0.
        self.nodes = 0
        self.statuses = []

    def evaluate(self, plan):
        return full_score(self.scenarios, self.prices, plan, self.capacity, PEAK_STEPS, PEAK_WEIGHT)

    def remaining(self, limit=None):
        return (self.limit if limit is None else limit) - (perf_counter() - self.start)

    def build(self, *, conservative=False, signs=None, strengthen=False):
        builder, changes, states, modes, offset = build_model(
            self.scenarios, self.prices, self.initial, self.capacity, PEAK_STEPS, PEAK_WEIGHT,
            conservative, fixed_signs=signs, strengthen=strengthen,
        )
        return Model(builder.build(offset), changes, states, modes)

    def hint(self, model):
        charge, discharge, state = self.plan.T
        columns = np.r_[model.changes, model.changes + 1, model.states, model.modes]
        values = np.r_[EFFICIENCY * charge - discharge / EFFICIENCY, charge - discharge,
                       state, charge[self.surplus] > 1e-7]
        return columns.astype(np.int32), values

    def round(self, model, *, active=NO_MODES, use_lower=False, warm=False, limit=None):
        remaining = self.remaining(limit) - 0.005  # Reserve time to evaluate and return the candidate.
        if remaining < 0.002:
            return None
        values, bound, nodes, duration, status = solve_round(
            model.lp, model.modes, active, remaining, GAP, ABS_GAP, self.hint(model) if warm else None,
        )
        if use_lower:
            self.lower = max(self.lower, bound)
        self.duration += duration
        self.nodes += max(0, nodes)
        self.statuses.append(status)
        if values is None:
            return None
        signed_rate = values[model.changes]
        plan = np.column_stack((np.maximum(signed_rate, 0) / EFFICIENCY,
                                np.maximum(-signed_rate, 0) * EFFICIENCY, values[model.states]))
        tolerance = REPORT_TOLERANCE
        if not (np.max(abs(np.diff(np.r_[self.initial, plan[:, 2]]) - DT * signed_rate)) <= tolerance
                and np.min(plan[:, 2]) >= 0.1 * self.capacity - tolerance
                and np.max(plan[:, 2]) <= 0.9 * self.capacity + tolerance
                and np.max(plan[:, :2]) <= POWER + tolerance):
            raise RuntimeError("Projected plan violates a physical constraint")
        value = self.evaluate(plan)
        if value < self.objective:
            self.objective, self.plan = value, plan
        return values

    def primal(self, limit=None):
        if self.remaining(limit) < 0.015:
            return
        found = self.round(self.build(conservative=True), limit=limit)
        if found is not None and self.remaining(limit) > 0.015:
            self.round(self.build(signs=self.plan[:, 0] > 1e-9), limit=limit)

    def conflicts(self, model, values):
        w = values[model.changes[self.surplus]]
        p = values[model.changes[self.surplus] + 1]
        c = (p - EFFICIENCY * w) / (1 - EFFICIENCY**2)
        d = (EFFICIENCY**2 * p - EFFICIENCY * w) / (1 - EFFICIENCY**2)
        return np.minimum(c, d)

    def needs_repair(self):
        return self.objective - self.lower > max(ABS_GAP, GAP * abs(self.objective)) + REPORT_TOLERANCE

    def result(self, first_conflicts, promoted, initial_interval):
        if self.lower > self.objective + REPORT_TOLERANCE:
            raise RuntimeError(f"Inconsistent global interval ({self.lower}, {self.objective})")
        return SolveReport(self.plan, self.objective, min(self.objective, self.lower), perf_counter() - self.start,
                           self.duration, " + ".join(self.statuses), len(self.statuses), self.nodes, len(self.surplus),
                           first_conflicts, promoted, self.limit, *initial_interval)


def solve(scenarios, timestamps, initial, *, method, time_limit, capacity=CAPACITY,
          repair_batch=REPAIR_BATCH, repair_rounds=REPAIR_ROUNDS, seed_plan=None):
    if method not in (*METHODS, ROLLING_METHOD):
        raise ValueError(f"Unknown method {method}")
    search = DispatchSearch(scenarios, timestamps, initial, capacity, time_limit)
    if method == "warm":
        search.primal(limit=min(0.40, time_limit * 0.35))
    if method == ROLLING_METHOD and seed_plan is not None:
        value = search.evaluate(seed_plan)
        if value < search.objective:
            search.plan, search.objective = seed_plan, value
    if method in {"strong", "warm", ROLLING_METHOD}:
        hull = search.build(strengthen=True)
        active = np.arange(len(hull.modes), dtype=np.int32)
        search.round(hull, active=active, use_lower=True, warm=method in {"warm", ROLLING_METHOD})
        return search.result(0, len(active), (np.nan, np.nan))
    if method != "screen":
        search.primal()
    if search.remaining() < 0.015:
        return search.result(0, 0, (search.objective, search.lower))
    hull = search.build(strengthen=True)
    values = search.round(hull, use_lower=True)
    if method == "screen" and search.needs_repair():
        search.primal()
    initial_interval = search.objective, search.lower
    if values is None:
        return search.result(0, 0, initial_interval)
    conflicts = search.conflicts(hull, values)
    first_conflicts = int((conflicts > 1e-6).sum())
    active = NO_MODES
    if method in {"repair", "screen"}:
        for _ in range(repair_rounds):
            if not search.needs_repair() or search.remaining() < 0.015:
                break
            ordered = np.argsort(-conflicts, kind="stable")
            new = np.setdiff1d(ordered[conflicts[ordered] > 1e-6], active)
            if not len(new):
                break
            new = new[np.argsort(-conflicts[new], kind="stable")][:repair_batch]
            active = np.union1d(active, new).astype(np.int32)
            values = search.round(hull, active=active, use_lower=True, warm=True)
            if values is None:
                break
            conflicts = search.conflicts(hull, values)
    return search.result(first_conflicts, len(active), initial_interval)
