"""Check the generalized lower-bound subproblem on native-scale path arrays."""

import argparse
from pathlib import Path

import numpy as np

from verify_risk_scope import (DATA, DESIGNS, NUMERICAL_TOLERANCE, assemble_case,
                               graph_chain, hull_lp, native_function, original_objective,
                               supports, write_csv)


def audit(kernel):
    native = native_function(kernel)
    rows = []
    for source, design in zip(DATA, DESIGNS, strict=True):
        with np.load(source) as dataset:
            # Use the same prespecified chronological ordinal in each cohort.
            case = assemble_case(dataset, source.stem.removesuffix("_800"), 20, 1, design, 48, 800)
            full, compressed, error = supports(case, np.zeros(case.horizon), .30)
            splits = (0, case.horizon // 2, case.horizon - 1)
            base, conditional, increments = graph_chain(native, case, compressed, splits)
            raw, raw_conditional, _ = graph_chain(native, case, full, splits)
            assert raw - error - NUMERICAL_TOLERANCE <= base <= raw + NUMERICAL_TOLERANCE
            assert np.all(conditional >= raw_conditional - error - NUMERICAL_TOLERANCE)
            assert np.all(conditional <= raw_conditional + NUMERICAL_TOLERANCE)
            optlp = hull_lp(case, compressed)
            assert abs(optlp - base) <= NUMERICAL_TOLERANCE
            for j, t in enumerate(splits):
                for sign in (0, 1):
                    child_lp = hull_lp(case, compressed, (t, sign))
                    assert abs(conditional[j, sign] - child_lp) <= NUMERICAL_TOLERANCE
                    path = increments[j, sign]
                    power = case.to_power(path)
                    states = case.initial + np.cumsum(path)
                    assert power.min() >= -case.discharge_max - 1e-8
                    assert power.max() <= case.charge_max + 1e-8
                    assert states.min() >= case.low - 1e-8 and states.max() <= case.high + 1e-8
                    assert (2 * sign - 1) * power[t] >= -1e-8
                    candidate = original_objective(case, power)
                    assert candidate >= conditional[j, sign] - NUMERICAL_TOLERANCE
                    rows.append(dict(home=case.home, issue=case.issue, design=case.design,
                                     period=t, sign=sign, candidate=candidate,
                                     bound=conditional[j, sign], independent_lp=child_lp,
                                     base_bound=base, independent_base_lp=optlp,
                                     input_points=sum(len(inc) for inc, _ in full),
                                     compressed_points=sum(len(inc) for inc, _ in compressed)))
            print(f"{case.home} {design}: checked one scalar-chain anchor and six branches", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write_csv(args.out, audit(args.kernel))


if __name__ == "__main__":
    main()
