"""Compare both solver views after adding a cut and fixing a cloned mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np

from run_conditional_scip import MirroredScip


def silent_highs():
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.setOptionValue("threads", 1)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    core = silent_highs()
    # min x + 2y + 0.1z; x + y >= 1; x <= 0.4 + z.
    core.addCols(3, np.array([1., 2., .1]), np.zeros(3), np.array([2., 2., 1.]),
                 0, np.zeros(4, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0))
    core.addRows(1, np.array([1.]), np.array([np.inf]), 2, np.array([0, 2], dtype=np.int32),
                 np.array([0, 1], dtype=np.int32), np.ones(2))
    trial = MirroredScip()
    assert trial.passModel(core.getLp()) == highspy.HighsStatus.kOk
    trial.addRows(1, np.array([-np.inf]), np.array([.4]), 2, np.array([0, 2], dtype=np.int32),
                  np.array([0, 2], dtype=np.int32), np.array([1., -1.]))
    answers = {}
    for mode, known in ((0, 1.6), (1, 1.1)):
        clone = MirroredScip()
        assert clone.passModel(trial.getLp()) == highspy.HighsStatus.kOk
        fixing = np.array([mode], dtype=float)
        assert clone.changeColsBounds(1, np.array([2], dtype=np.int32),
                                      fixing, fixing) == highspy.HighsStatus.kOk
        assert abs(clone.getLp().col_lower_[2] - mode) < 1e-12
        assert abs(clone.getLp().col_upper_[2] - mode) < 1e-12
        scip = clone.advance(perf_counter(), 3.)
        assert scip[3] == "Optimal" and abs(scip[1].objective_function_value - known) < 1e-9
        independent = silent_highs()
        assert independent.passModel(clone.getLp()) == highspy.HighsStatus.kOk
        assert independent.run() == highspy.HighsStatus.kOk
        assert abs(independent.getObjectiveValue() - known) < 1e-9
        assert not clone.getBasis().valid
        answers[str(mode)] = dict(analytic=known, independent_scip=scip[1].objective_function_value,
                                  independent_highs=independent.getObjectiveValue())
    assert np.array_equal(np.asarray(trial.getLp().col_lower_), np.zeros(3))
    assert np.array_equal(np.asarray(trial.getLp().col_upper_), np.array([2., 2., 1.]))
    args.out.write_text(json.dumps(answers, indent=2) + "\n")


if __name__ == "__main__":
    main()
