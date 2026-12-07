"""Audit generalized separable risk graphs against independent LPs and physical MILPs."""

from __future__ import annotations

import argparse
import csv
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import coo_matrix


ROOT = Path(__file__).resolve().parents[2]
DATA = (ROOT / "r5/validation/fixtures/raw_residential4_800.npz",
        ROOT / "r5/validation/ausgrid_fixtures/residential_au_001_800.npz",
        ROOT / "r5/validation/ausgrid_fixtures/residential_au_003_800.npz")
DESIGNS = ("two_peak_cvar", "spectral_throughput", "worst_case_peak")
NUMERICAL_TOLERANCE = 2e-7


@dataclass(frozen=True)
class Term:
    name: str
    mode: str
    alpha: float
    cost: float
    peak: bool
    periods: np.ndarray
    weight: np.ndarray
    slope: np.ndarray
    offset: np.ndarray

    def stage(self, power):
        values = self.weight * np.maximum(self.slope * power[None, :, None] + self.offset, 0.)
        return values.sum(axis=2)

    def loss(self, power):
        values = self.stage(power)[:, self.periods]
        return values.max(axis=1) if self.peak else values.sum(axis=1)


@dataclass(frozen=True)
class Case:
    home: str
    issue: str
    design: str
    profile: np.ndarray
    mass: np.ndarray
    terms: tuple
    tariff: np.ndarray
    state_cost: np.ndarray
    initial: float
    low: float = .4
    high: float = 3.6
    charge_max: float = 2.2
    discharge_max: float = 1.8
    eta_c: float = .94
    eta_d: float = .88
    dt: float = .5
    center: float = 2.
    terminal: float = .24

    @property
    def horizon(self):
        return self.profile.shape[1]

    def to_increment(self, power):
        return self.dt * np.where(power >= 0., self.eta_c * power, power / self.eta_d)

    def to_power(self, increment):
        return np.where(increment >= 0., increment / self.eta_c, increment * self.eta_d) / self.dt


def assemble_case(dataset, home, row, block, design, horizon, paths):
    profile = np.asarray(dataset["panel"][row, :paths, :horizon]) / 50.
    scenarios, horizon = profile.shape
    limits = float(dataset["limit"][row]) / 50.
    times = dataset["target"][row, :horizon]
    hours = times.astype("datetime64[h]").astype(int) % 24
    prices = .22 + .26 * ((hours >= 16) & (hours < 21)) + .035 * ((hours >= 7) & (hours < 11))
    periods = np.arange(horizon)
    mass = 1. + np.mod(3 * np.arange(scenarios) + row, 7) / 6.
    mass /= mass.sum()
    dt = .5

    def term(name, mode, alpha, cost, peak, selection, slopes, offsets, weights):
        shape = (scenarios, horizon, len(slopes))
        values = np.stack(np.broadcast_arrays(*offsets, profile)[:-1], axis=2)
        return Term(name, mode, alpha, cost, peak, selection,
                    np.broadcast_to(weights, shape), np.broadcast_to(slopes, shape), values)

    terms = [term("settlement_reversal", "mean", 0., 1., False, periods,
                  [-1.], [-profile], dt * (prices - .08)[None, :, None]),
             term("cumulative_excursions", "cvar", .88, .8, False, periods,
                  [-1., +1.], [-profile, profile - limits], dt),
             term("early_export_peak", "cvar", .80, .36, True, periods[:horizon // 2],
                  [-1.], [-profile - .12], 1.),
             term("late_import_peak", "cvar", .74, .51, True, periods[horizon // 2:],
                  [+1.], [profile - .65 * limits], 1.)]
    if design == "spectral_throughput":
        # Prespecified synthetic ageing multipliers, not measured cell temperatures.
        s, t = np.ogrid[:scenarios, :horizon]
        wear = dt * (.6 + np.mod(7 * s + 3 * t + row, 17) / 8.)
        weight = np.stack((1.25 * wear, wear), axis=2)
        for name, mode, alpha, coefficient in (("wear_mean", "mean", 0., .023),
                                                ("wear_tail_75", "cvar", .75, .045),
                                                ("wear_tail_94", "cvar", .94, .087)):
            terms.append(term(name, mode, alpha, coefficient, False, periods, [-1., +1.],
                              [0., 0.], weight))
    elif design == "worst_case_peak":
        terms.append(term("max_export_scenario", "worst", 1., .11, True, periods,
                          [-1.], [-profile], 1.))
    return Case(home, str(dataset["origins"][row]), design, profile, mass, tuple(terms),
                dt * prices, .006 * (1. + (periods % 3)), (1.4, 2.0, 3.0)[block % 3])


def distribution(term, losses, mass):
    if term.mode == "mean":
        return mass.copy()
    if term.mode == "worst":
        q = np.zeros(len(mass))
        q[np.argmax(losses)] = 1.
        return q
    cap = mass / (1. - term.alpha)
    order = np.argsort(-losses, kind="stable")
    q = np.zeros(len(mass))
    q[order] = np.clip(1. - np.r_[0., np.cumsum(cap[order])[:-1]], 0., cap[order])
    assert np.all(q <= cap + 1e-12) and abs(q.sum() - 1.) <= 2e-12
    return q


def original_objective(case, power):
    states = case.initial + np.cumsum(case.to_increment(power))
    value = float(case.tariff @ power + case.state_cost @ states
                  + case.terminal * abs(states[-1] - case.center))
    for term in case.terms:
        losses = term.loss(power)
        value += term.cost * float(distribution(term, losses, case.mass) @ losses)
    return value


class LinearProblem:
    """Independent epigraph model using the original risk objective throughout."""

    def __init__(self):
        self.columns, self.rows, self.rhs = [], [], []

    def variables(self, shape, cost=0., low=0., high=np.inf, integer=0):
        indexes = len(self.columns) + np.arange(np.prod(shape)).reshape(shape)
        fields = (np.broadcast_to(x, shape).ravel() for x in (cost, low, high, integer))
        self.columns.extend(zip(*fields))
        return indexes

    def row(self, terms, rhs=0.):
        self.rows.append(terms)
        self.rhs.append(rhs)

    def solve(self):
        triples = [(i, j, x) for i, row in enumerate(self.rows) for j, x in row if x != 0.]
        a, b, data = map(np.asarray, zip(*triples))
        matrix = coo_matrix((data, (a.astype(int), b.astype(int))),
                            shape=(len(self.rows), len(self.columns))).tocsc()
        cost, low, high, integrality = map(np.asarray, zip(*self.columns))
        result = milp(cost, integrality=integrality, bounds=Bounds(low, high),
                      constraints=LinearConstraint(matrix, -np.inf, self.rhs),
                      options={"mip_rel_gap": 1e-10})
        if not result.success:
            raise RuntimeError(result.message)
        return result


def physical_reference(case, branch=None, *, relaxed=False):
    h = case.horizon
    n = len(case.mass)
    lp = LinearProblem()
    charge = lp.variables((h,), case.tariff, high=case.charge_max)
    discharge = lp.variables((h,), -case.tariff, high=case.discharge_max)
    state = lp.variables((h,), case.state_cost, low=case.low, high=case.high)
    mode_lower, mode_upper = np.zeros(h), np.ones(h)
    if branch is not None:
        mode_lower[branch[0]] = mode_upper[branch[0]] = branch[1]
    mode = lp.variables((h,), low=mode_lower, high=mode_upper, integer=not relaxed)
    terminal = lp.variables((1,), case.terminal)[0]
    for t in range(h):
        lp.row([(charge[t], 1.), (mode[t], -case.charge_max)])
        lp.row([(discharge[t], 1.), (mode[t], case.discharge_max)], case.discharge_max)
        evolve = [(state[t], 1.), (charge[t], -case.dt * case.eta_c),
                  (discharge[t], case.dt / case.eta_d)]
        if t:
            evolve.append((state[t - 1], -1.))
        rhs = case.initial if t == 0 else 0.
        lp.row(evolve, rhs)
        lp.row([(i, -v) for i, v in evolve], -rhs)
    lp.row([(state[-1], 1.), (terminal, -1.)], case.center)
    lp.row([(state[-1], -1.), (terminal, -1.)], -case.center)

    for term in case.terms:
        q = term.weight.shape[2]
        atoms = lp.variables((n, len(term.periods), q))
        loss = lp.variables((n,), term.cost * case.mass if term.mode == "mean" else 0.)
        for s in range(n):
            total = []
            for j, t in enumerate(term.periods):
                atom = [(atoms[s, j, k], term.weight[s, t, k]) for k in range(q)]
                for k in range(q):
                    a, b = term.slope[s, t, k], term.offset[s, t, k]
                    lp.row([(charge[t], a), (discharge[t], -a), (atoms[s, j, k], -1.)], -b)
                if term.peak:
                    lp.row([*atom, (loss[s], -1.)])
                else:
                    total.extend(atom)
            if not term.peak:
                lp.row([*total, (loss[s], -1.)])
        if term.mode == "mean":
            continue
        threshold = lp.variables((1,), term.cost)[0]
        if term.mode == "worst":
            for s in range(n):
                lp.row([(loss[s], 1.), (threshold, -1.)])
        else:
            excess = lp.variables((n,), term.cost * case.mass / (1. - term.alpha))
            for s in range(n):
                lp.row([(loss[s], 1.), (threshold, -1.), (excess[s], -1.)])
    answer = lp.solve()
    power = answer.x[charge] - answer.x[discharge]
    if not relaxed:
        assert np.min(answer.x[charge] + answer.x[discharge] - np.abs(power)) >= -1e-8
        np.testing.assert_allclose(answer.x[charge] + answer.x[discharge], np.abs(power), atol=1e-8, rtol=0.)
        assert abs(original_objective(case, power) - answer.fun) <= NUMERICAL_TOLERANCE
    return float(answer.fun), power


def support_atoms(case, anchor):
    weighted = [[] for _ in range(case.horizon)]
    for term in case.terms:
        q = term.cost * distribution(term, term.loss(anchor), case.mass)
        if term.peak:
            selected = term.periods[np.argmax(term.stage(anchor)[:, term.periods], axis=1)]
        for t in term.periods:
            local = q * (selected == t) if term.peak else q
            w = (term.weight[:, t] * local[:, None]).ravel()
            triples = zip(w, term.slope[:, t].ravel(), term.offset[:, t].ravel(), strict=True)
            weighted[t].extend((mass, slope, offset) for mass, slope, offset in triples if mass > 0.)
    return weighted


def graph(tariff, atoms, interval, width):
    low, high = interval
    constant, slope = 0., tariff
    retained, groups = [], {}
    for mass, a, b in atoms:
        if a == 0.:
            constant += mass * max(b, 0.)
            continue
        knot, jump = -b / a, mass * abs(a)
        if a < 0.:
            constant += mass * b
            slope += mass * a
        if knot <= low:
            slope += jump
            constant -= jump * knot
        elif knot < high:
            if width <= 0. or knot == 0.:
                retained.append((knot, jump))
            else:
                key = (int(knot >= 0.), int(np.floor(knot / width)))
                groups.setdefault(key, []).append((knot, jump))
    epsilon = 0.
    for group in groups.values():
        knots, jumps = np.asarray(group).T
        mass = jumps.sum()
        center = float(jumps @ knots) / mass
        retained.append((center, mass))
        if len(group) > 1:
            # The Jensen defect reaches its maximum at the weighted center.
            epsilon = max(epsilon, float(jumps @ np.maximum(center - knots, 0.)))
    knots = np.unique(np.r_[low, high, 0., [k for k, _ in retained]])
    values = constant + slope * knots
    for kink, jump in retained:
        values += jump * np.maximum(knots - kink, 0.)
    return knots, values, epsilon


def supports(case, anchor, width):
    structures = support_atoms(case, anchor)
    interval = (-case.discharge_max, case.charge_max)
    raw = [graph(case.tariff[t], item, interval, 0.) for t, item in enumerate(structures)]
    reduced = [graph(case.tariff[t], item, interval, width) for t, item in enumerate(structures)]
    for (p1, f1, _), (p2, f2, epsilon) in zip(raw, reduced, strict=True):
        # Both interpolants are affine between every pair of these joint knots.
        check = np.union1d(p1, p2)
        losses = np.interp(check, p1, f1) - np.interp(check, p2, f2)
        assert losses.min() >= -2e-12 and losses.max() <= epsilon + 2e-12
    exact = [(case.to_increment(k), v) for k, v, _ in raw]
    compressed = [(case.to_increment(k), v) for k, v, _ in reduced]
    return exact, compressed, sum(e for _, _, e in reduced)


def hull_lp(case, graphs, branch=None):
    """Independent convex-combination LP for each unconditioned/conditioned DP bound."""
    allowed = []
    for t, (inc, values) in enumerate(graphs):
        in_branch = np.ones(len(inc), dtype=bool)
        if branch is not None and t == branch[0]:
            in_branch = inc >= 0. if branch[1] else inc <= 0.
        allowed.append((inc[in_branch], values[in_branch]))
    width = 1 + sum(len(inc) for inc, _ in allowed)
    equals = np.zeros((case.horizon, width))
    increments = np.zeros_like(equals)
    cost = np.zeros(width)
    index = 0
    for t, (inc, value) in enumerate(allowed):
        span = slice(index, index + len(inc))
        equals[t, span] = 1.
        increments[t:, span] = inc
        cost[span] = value
        index += len(inc)
    cost += case.state_cost @ increments
    cost[-1] = case.terminal
    term_upper = increments[-1].copy()
    term_lower = -term_upper
    term_upper[-1] = term_lower[-1] = -1.
    rhs = np.r_[np.full(case.horizon, case.high - case.initial),
                np.full(case.horizon, case.initial - case.low),
                case.center - case.initial, case.initial - case.center]
    solution = linprog(cost, A_eq=equals, b_eq=np.ones(case.horizon),
                       A_ub=np.vstack((increments, -increments, term_upper, term_lower)),
                       b_ub=rhs, method="highs")
    assert solution.success, solution.message
    return float(solution.fun + case.initial * case.state_cost.sum())


def native_function(shared):
    library = ctypes.CDLL(str(shared.resolve()))
    f = library.solve_risk_graph
    f.restype = ctypes.c_int
    f.argtypes = ([ctypes.c_int] + [ctypes.c_double] * 5 + [ctypes.c_void_p] * 4
                  + [ctypes.c_int] + [ctypes.c_void_p] * 4)
    return f


def graph_chain(f, case, graphs, splits):
    offsets = np.asarray(np.r_[0, np.cumsum([len(x) for x, _ in graphs])], dtype=np.int32)
    increments = np.concatenate([x for x, _ in graphs])
    values = np.concatenate([v for _, v in graphs])
    modes = np.asarray(splits, dtype=np.int32)
    base, branch = np.empty(1), np.empty((len(splits), 2))
    actions = np.empty((len(splits), 2, case.horizon))
    status = f(case.horizon, case.initial, case.low, case.high, case.center, case.terminal,
               offsets.ctypes.data, increments.ctypes.data, values.ctypes.data, case.state_cost.ctypes.data,
               len(splits), modes.ctypes.data, base.ctypes.data, branch.ctypes.data, actions.ctypes.data)
    assert status == 0, status
    return base.item(), branch, actions


def audit_case(f, case, width):
    splits = (0, case.horizon // 2, case.horizon - 1)
    branches = tuple((t, s) for t in splits for s in (0, 1))
    optimum, _ = physical_reference(case)
    exact_children = np.asarray([physical_reference(case, b)[0] for b in branches]).reshape((-1, 2))
    np.testing.assert_allclose(exact_children.min(axis=1), optimum, atol=NUMERICAL_TOLERANCE, rtol=0.)
    _, relaxed = physical_reference(case, relaxed=True)
    # No solve uses the integer optimum to choose a risk weight or an upper candidate.
    anchors = (np.zeros(case.horizon), relaxed)
    upper = original_objective(case, anchors[0])
    max_lower = -np.inf
    max_sign = np.full_like(exact_children, -np.inf)
    audits = []
    for label, anchor in zip(("idle", "relaxed_net_power"), anchors, strict=True):
        full, compressed, error = supports(case, anchor, width)
        full_base, full_branch, _ = graph_chain(f, case, full, splits)
        base, branch, act = graph_chain(f, case, compressed, splits)
        assert full_base - error - NUMERICAL_TOLERANCE <= base <= full_base + NUMERICAL_TOLERANCE
        assert np.all(full_branch - error - NUMERICAL_TOLERANCE <= branch)
        assert np.all(branch <= full_branch + NUMERICAL_TOLERANCE)
        for label_graph, graphs, v, pairs in (("full", full, full_base, full_branch),
                                              ("compressed", compressed, base, branch)):
            targets = np.asarray([hull_lp(case, graphs, b) for b in branches]).reshape((-1, 2))
            lp_error = float(abs(v - hull_lp(case, graphs)))
            max_lp_error = max(lp_error, float(np.max(np.abs(pairs - targets))))
            assert max_lp_error <= NUMERICAL_TOLERANCE
            assert v <= optimum + NUMERICAL_TOLERANCE
            assert np.all(pairs <= exact_children + NUMERICAL_TOLERANCE)
            assert np.all(pairs >= v - NUMERICAL_TOLERANCE)
            audits.append(dict(home=case.home, issue=case.issue, design=case.design, anchor=label,
                               graph=label_graph, optimum=optimum, base=v, conditioned=pairs.min(axis=1).max(),
                               max_lp_error=max_lp_error, coarsening_limit=error,
                               point_count=sum(len(x) for x, _ in graphs)))
        for j, period in enumerate(splits):
            for sign in (0, 1):
                energy = act[j, sign]
                power = case.to_power(energy)
                states = case.initial + np.cumsum(energy)
                assert power.min() >= -case.discharge_max - 1e-8
                assert power.max() <= case.charge_max + 1e-8
                assert states.min() >= case.low - 1e-8 and states.max() <= case.high + 1e-8
                assert (2 * sign - 1) * power[period] >= -1e-8
                candidate = original_objective(case, power)
                assert candidate >= exact_children[j, sign] - NUMERICAL_TOLERANCE
                upper = min(upper, candidate)
        max_lower = max(max_lower, base)
        max_sign = np.maximum(max_sign, branch)
    # The floating certificate reserves the audit's full objective tolerance.
    guarded = max_sign - NUMERICAL_TOLERANCE
    safe_fix = guarded > upper + NUMERICAL_TOLERANCE
    assert not np.any(safe_fix.all(axis=1))
    assert np.all(exact_children[safe_fix] > upper)
    return audits, dict(home=case.home, issue=case.issue, design=case.design, initial=case.initial,
                        limited_physical_optimum=optimum, candidate=upper, base=max_lower,
                        conditioned=max(max_lower, float(guarded.min(axis=1).max())),
                        validated_safe_fixes=int(safe_fix.sum()))


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def aggregate(cases, audits):
    return dict(fixture_count=len(cases), dp_lp_objectives=len(audits) * 7,
                independently_solved_milps=len(cases) * 7,
                recomputed_branch_upper_candidates=len(cases) * 2 * 6,
                max_native_lp_abs_error=max(a["max_lp_error"] for a in audits),
                by_design={version: dict(
                    objectives=len(rows),
                    raised_conditioned_bound=sum(c["conditioned"] - c["base"] > 1e-6 for c in rows),
                    safe_split_halves=sum(c["validated_safe_fixes"] for c in rows),
                    cases_with_safe_fix=sum(c["validated_safe_fixes"] > 0 for c in rows),
                    median_candidate_suboptimality=float(np.median([
                        c["candidate"] - c["limited_physical_optimum"] for c in rows])),
                ) for version in DESIGNS for rows in [[c for c in cases if c["design"] == version]]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=float, default=.30)
    parser.add_argument("--dates", type=int, default=6)
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--paths", type=int, default=16)
    params = parser.parse_args()
    if (not 1 <= params.dates <= 40 or not 3 <= params.horizon <= 48
            or not 2 <= params.paths <= 800 or params.width <= 0.):
        parser.error("Require 1–40 dates, 3–48 periods, 2–800 paths, and a positive width")
    params.out.mkdir(parents=True, exist_ok=False)
    lib = params.out / "generic_graph.so"
    subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-shared", "-fPIC",
                    str(Path(__file__).with_name("generic_graph.cpp")), "-o", str(lib)], check=True)
    native = native_function(lib)
    all_audits, all_cases = [], []
    for data in DATA:
        with np.load(data) as source:
            dates = np.linspace(0, len(source["origins"]) - 1, params.dates).round().astype(int)
            for j, index in enumerate(dates):
                for design in DESIGNS:
                    case = assemble_case(source, data.stem.removesuffix("_800"), index, j, design,
                                         params.horizon, params.paths)
                    audited, summary = audit_case(native, case, params.width)
                    all_audits.extend(audited)
                    all_cases.append(summary)
            print(f"{data.stem}: {len(dates) * len(DESIGNS)} completed physical objectives", flush=True)
    write_csv(params.out / "objectives.csv", all_cases)
    write_csv(params.out / "cross_checks.csv", all_audits)
    totals = aggregate(all_cases, all_audits)
    totals.update(horizon=params.horizon, paths=params.paths, width=params.width,
                  issue_count_per_household=params.dates)
    (params.out / "summary.json").write_text(json.dumps(totals, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(totals, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
