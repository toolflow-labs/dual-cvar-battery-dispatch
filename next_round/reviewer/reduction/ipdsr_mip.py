"""Exact count projection of the equal-mass IPDSR equation (5) selection MIP."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import highspy
import numpy as np

from cut_dispatch import MatrixBuilder, highs_model


@dataclass
class Selection:
    counts: np.ndarray
    status: str
    loss: float
    lower: float
    elapsed: float
    ran: bool


def upper_tail_counts(losses, counts, tail_units):
    order = np.argsort(-losses, kind="stable")
    weights = counts[order]
    before = np.cumsum(weights) - weights
    taken = np.zeros(len(losses))
    taken[order] = np.clip(tail_units - before, 0., weights)
    return taken


def weighted_objective(values, counts, tail_fraction, risk_weights):
    total = sum(counts)
    result = values[:, 0] @ counts / total
    tail_units = tail_fraction * total
    for j, weight in enumerate(risk_weights, 1):
        risk = values[:, j]
        result += weight * (risk @ upper_tail_counts(risk, counts, tail_units)) / tail_units
    return float(result)


def select(values, size, tail_fraction, risk_weights, seed, *, start, budget, relative=1e-8, objective_tolerance=0.):
    """Find nonzero representative counts preserving equal-mass cluster assignments.

    All originals have probability 1/N. The projected integer counts describe
    precisely the column sums of the original assignment matrix because the
    only original-to-representative restriction is self-assignment. Each
    risk column has a separate endogenous VaR and tail count.
    """
    started = perf_counter()
    n = len(values)
    if not 1 <= size <= n:
        raise ValueError("Representative count must fit the scenario set")
    if sum(seed) != n or np.count_nonzero(seed) != size:
        raise ValueError("Seed must represent an admissible original partition")
    if not 0 < tail_fraction < 1 or values.shape != (n, len(risk_weights) + 1):
        raise ValueError("Inconsistent loss matrix or tail probability")
    original_target = weighted_objective(values, np.ones(n), tail_fraction, risk_weights)
    original_seed_loss = abs(weighted_objective(values, seed, tail_fraction, risk_weights) - original_target)

    # Column-wise centering keeps the expression unchanged in the objective
    # discrepancy and tightens coefficient ranges without changing rank.
    values = values - values.mean(axis=0)
    target = weighted_objective(values, np.ones(n), tail_fraction, risk_weights)
    scale = max(1., np.max(np.abs(values)))
    values, target = values / scale, target / scale
    builder = MatrixBuilder()
    chosen = np.array([builder.variable(0, 1, integer=True) for _ in range(n)])
    mass = np.array([builder.variable(0, n - size + 1, integer=True) for _ in range(n)])
    error = builder.variable(0, cost=1.)
    seed_columns = list(chosen) + list(mass) + [error]
    seed_values = list(seed > 0) + list(seed) + [original_seed_loss / scale]
    builder.constraint([(j, 1.) for j in chosen], lower=size, upper=size)
    builder.constraint([(j, 1.) for j in mass], lower=n, upper=n)
    for active, number in zip(chosen, mass, strict=True):
        builder.constraint([(number, 1.), (active, -1.)], lower=0.)
        builder.constraint([(number, 1.), (active, -(n - size + 1))], upper=0.)
    reduced_score = list(zip(mass, values[:, 0] / n, strict=True))

    tail_units = tail_fraction * n
    for j, weight in enumerate(risk_weights, 1):
        loss = values[:, j]
        order = np.argsort(loss, kind="stable")
        var = [builder.variable(0, 1, integer=True) for _ in range(n)]
        above = [builder.variable(0, 1) for _ in range(n)]
        tails = [builder.variable(0, tail_units) for _ in range(n)]
        builder.constraint([(i, 1.) for i in var], lower=1., upper=1.)
        builder.constraint([(i, 1.) for i in tails], lower=tail_units, upper=tail_units)
        seed_tail = upper_tail_counts(np.arange(n), seed[order], tail_units)
        # Choose the smallest index in the current tail; at ties its identity
        # does not affect the numerical weighted CVaR.
        pivot = int(np.flatnonzero(seed_tail > 0.)[0])
        seed_columns.extend(var + above + tails)
        seed_values.extend(np.arange(n) == pivot)
        seed_values.extend(np.arange(n) > pivot)
        seed_values.extend(seed_tail)
        for i, orig in enumerate(order):
            counter = [(above[i], 1.)]
            if i:
                counter += [(above[i - 1], -1.), (var[i - 1], -1.)]
            builder.constraint(counter, lower=0., upper=0.)
            builder.constraint([(var[i], 1.), (chosen[orig], -1.)], upper=0.)
            builder.constraint([(tails[i], 1.), (mass[orig], -1.)], upper=0.)
            # Positive tail is possible only at/above the VaR pivot.
            builder.constraint([(tails[i], 1.), (above[i], -tail_units), (var[i], -tail_units)], upper=0.)
            # Above the pivot, all selected mass contributes to the tail.
            builder.constraint([(tails[i], 1.), (mass[orig], -1.),
                                (above[i], -(n - size + 1))], lower=-(n - size + 1))
            reduced_score.append((tails[i], weight * loss[orig] / tail_units))
    builder.constraint([*reduced_score, (error, -1.)], upper=target)
    builder.constraint([*reduced_score, (error, 1.)], lower=target)

    solver = highs_model(mip_rel_gap=relative)
    absolute_tolerance = objective_tolerance * max(abs(original_target), 1.) / scale
    solver.setOptionValue("mip_abs_gap", max(1e-9, absolute_tolerance))
    assert solver.passModel(builder.build(0.)) == highspy.HighsStatus.kOk
    assert solver.setSolution(len(seed_columns), np.asarray(seed_columns, dtype=np.int32),
                              np.asarray(seed_values, dtype=float)) == highspy.HighsStatus.kOk
    remaining = budget - (perf_counter() - start)
    if remaining <= .0002:
        return Selection(seed, "Skipped for deadline", original_seed_loss, 0.,
                         perf_counter() - started, False)
    solver.setOptionValue("time_limit", remaining)
    solver.run()
    status = solver.modelStatusToString(solver.getModelStatus())
    solution = solver.getSolution()
    if not solution.value_valid:
        return Selection(seed, status, original_seed_loss, 0., perf_counter() - started, True)
    raw = np.array(solution.col_value)
    answer = raw[mass].round().astype(int)
    if np.count_nonzero(answer) != size or answer.sum() != n or np.any(answer < 0):
        raise RuntimeError("The selector returned an inadmissible mass vector")
    value = abs(weighted_objective(values, answer, tail_fraction, risk_weights) - target)
    attained = float(sum(raw[j] * c for j, c in reduced_score))
    calculated = weighted_objective(values, answer, tail_fraction, risk_weights)
    np.testing.assert_allclose(attained, calculated, atol=2e-7, rtol=0.)
    assert value <= raw[error] + 2e-7
    if status == "Optimal":
        np.testing.assert_allclose(value, raw[error], atol=2e-7, rtol=0.)
    bound = max(0., solver.getInfo().mip_dual_bound) * scale
    return Selection(answer, status, value * scale, bound, perf_counter() - started, True)
