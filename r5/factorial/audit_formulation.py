"""Independent affine coordinate, original-cost and archived fixture checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from run_factorial import ROOT, cold, fixture_panels
from condensed_master import condensed_soc
from coordinates import explicit_soc, to_signed
from cut_dispatch import DT, ETA, POWER, Window


def trial(window, actions):
    """Construct a physical trajectory by applying every inward energy limit."""
    state = window.initial
    plan = []
    for action in actions:
        rate = ETA*action if action >= 0. else action/ETA
        end = np.clip(state+DT*rate, .1*window.capacity, .9*window.capacity)
        rate = (end-state)/DT
        plan.append((max(0., rate/ETA), max(0., -ETA*rate), end))
        state = end
    values = np.zeros(5*window.h + 1)
    values[:-1].reshape(window.h, 5)[:, :3] = plan
    values[4:-1:5] = (actions >= 0.) & window.mode
    values[-1] = abs(state - .5*window.capacity)
    return values


def residual(lp, x):
    matrix = csr_matrix((lp.a_matrix_.value_, lp.a_matrix_.index_, lp.a_matrix_.start_),
                        shape=(lp.num_row_, lp.num_col_))
    a = matrix @ x
    return max(0., np.max(lp.row_lower_ - a), np.max(a - lp.row_upper_),
               np.max(lp.col_lower_ - x), np.max(x - lp.col_upper_))


def value(lp, x):
    return lp.col_cost_ @ x + lp.offset_


def check(cases):
    rng = np.random.default_rng(20261206)
    rows = []
    for sample, _, (site, origin, net, times, limit) in cases:
        for initial in (20.001, 100., 179.999):
            window = Window.make(net, times, initial, limit=limit)
            original = explicit_soc(window, integral=False)
            projected = condensed_soc(window, integral=False)
            for _ in range(12):
                vectors = np.array([trial(window, rng.uniform(-POWER, POWER, size=window.h))
                                    for _ in range(3)])
                # The midpoint exercises fractional mode values, including
                # simultaneous charge/discharge in periods without a mode.
                for x in (*vectors, vectors.mean(axis=0)):
                    signed = to_signed(x, window.h)
                    scale = max(1., abs(value(original, x)))
                    conversion = abs(value(original, x)-value(projected, signed))
                    residual_new = residual(projected, signed)
                    residual_explicit = residual(original, x)
                    assert conversion <= 1e-11 * scale
                    assert max(residual_new,residual_explicit) <= 2e-8
                    canonical = signed.copy()
                    blocks = canonical[:-1].reshape(window.h, 5)
                    rate = blocks[~window.mode,0]
                    blocks[~window.mode, 1] = np.maximum(ETA*rate, rate/ETA)
                    assert residual(projected, canonical) <= 2e-8
                    assert value(projected, canonical) <= value(projected, signed) + 2e-8
                    rows.append(dict(sample=sample, site=site, origin=origin, initial=initial,
                                     original_residual=residual_explicit, signed_residual=residual_new,
                                     affine_cost_error=conversion, p_retraction_cost_change=(
                                         value(projected, canonical)-value(projected, signed))))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--transfer-fixture", type=Path, nargs="*", default=())
    args = parser.parse_args()
    specs = fixture_panels(args.transfer_fixture)
    selections = []
    for cases, *_ in specs.values():
        for group in sorted(set(row[0] for row in cases)):
            pool = [row for row in cases if row[0] == group]
            selections.extend(pool[i] for i in (0, len(pool)//2, len(pool)-1))
    check(selections).to_csv(args.out, index=False)
    previous = ROOT / "r2/experiments/ablation"
    for label in ("primary", "stress"):
        cases = [row for row in specs[label][0] if len(row[2][2]) == 800]
        observed = cold.case_manifest(cases)
        frozen = pd.read_csv(previous / (label + "_windows.csv"))
        pd.testing.assert_frame_equal(observed, frozen, check_dtype=False)
    print(f"coordinate projection checks and frozen 800-case fixture digests passed: {args.out}")


if __name__ == "__main__":
    main()
