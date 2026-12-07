"""Compare the IPDSR projected selector to full assignment enumeration."""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "next_round/integration"))
import cold_confirmation  # Import the common environment paths.
from ipdsr_mip import select, weighted_objective


def independent_objective(matrix, weights, tail, risk_weights):
    mass = np.asarray(weights) / np.sum(weights)
    mean = np.average(matrix[:, 0], weights=mass)
    worst = 0.
    for metric_id, risk_weight in enumerate(risk_weights, 1):
        risk_values = matrix[:, metric_id]
        ru = [threshold + np.maximum(risk_values - threshold, 0.) @ mass / tail
              for threshold in risk_values[mass > 0.]]
        worst += risk_weight * min(ru)
    return mean + worst


def explicit_assignment(matrix, size, tail_fraction, risk_weights):
    n = len(matrix)
    target = independent_objective(matrix, np.ones(n), tail_fraction, risk_weights)
    best = np.inf
    assignments = 0
    scenarios = set(range(n))
    for reps in combinations(range(n), size):
        remainder = sorted(scenarios - set(reps))
        for destinations in product(reps, repeat=len(remainder)):
            # Explicit Eq. (5) binary v_ij, with representative self-assignment.
            v = np.zeros((n, n), dtype=int)
            v[reps, reps] = 1
            v[remainder, destinations] = 1
            counts = v.sum(axis=0)
            assert np.all(v.sum(axis=1) == 1)
            assert np.array_equal(np.flatnonzero(counts), np.asarray(reps))
            value = independent_objective(matrix, counts, tail_fraction, risk_weights)
            best = min(best, abs(target - value))
            assignments += 1
    return best, assignments


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "selector_audit.csv")
    args = parser.parse_args()
    rng = np.random.default_rng(11074)
    rows = []
    for n in (4, 5, 6, 7):
        for size in (2, 3):
            for tail in (.05, .25, .5):
                for count in (1, 2):
                    risks = (.5,) if count == 1 else (3., 1.5)
                    matrix = rng.integers(-3, 9, size=(n, count + 1)).astype(float)
                    if count == 1:
                        matrix[:, 1] = matrix[:, 0]
                    seed = np.zeros(n, dtype=int)
                    seed[:size] = 1
                    seed[0] += n - size
                    reference, assignments = explicit_assignment(matrix, size, tail, risks)
                    answer = select(matrix, size, tail, risks, seed, start=perf_counter(), budget=5.)
                    assert answer.status == "Optimal"
                    assert answer.lower <= reference + 2e-7
                    direct = independent_objective(matrix, answer.counts, tail, risks)
                    indirect = weighted_objective(matrix, answer.counts, tail, risks)
                    np.testing.assert_allclose(direct, indirect, atol=2e-12, rtol=0.)
                    np.testing.assert_allclose(answer.loss, reference, atol=2e-7, rtol=0.)
                    rows.append(dict(scenarios=n, representatives=size, risk_count=count, tail=tail,
                                     assignments=assignments, reference=reference,
                                     selection_value=answer.loss, selection_bound=answer.lower,
                                     max_explicit_discrepancy=abs(reference-answer.loss)))
    data = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    print(f"Verified {len(data)} cases, {data.assignments.sum()} assignment evaluations, "
          f"max error {data.max_explicit_discrepancy.max():.3g}")


if __name__ == "__main__":
    main()
