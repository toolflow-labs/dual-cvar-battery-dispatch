"""Expose SCIP linear row duals in original row order for the chain adapter."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from cross_engine import ScipBackend


class ScipDualBackend(ScipBackend):
    def __init__(self):
        super().__init__()
        self.model.setParam("numerics/feastol", 1e-7)
        self.model.setParam("numerics/dualfeastol", 1e-7)
        self.input_constraints = []
        self.optimal_lp = False
        self.promoted = False

    def passModel(self, lp):
        status = super().passModel(lp)
        constraints = self.model.getConss(transformed=False)
        self.input_constraints = sorted(constraints, key=lambda row: int(row.name[1:]))
        assert [row.name for row in self.input_constraints] == [f"r{i}" for i in range(lp.num_row_)]
        return status

    def addRows(self, count, *args):
        status = super().addRows(count, *args)
        if count:
            self.input_constraints.extend(self.model.getConss(transformed=False)[-count:])
        assert len(self.input_constraints) == self.rows
        return status

    def changeColsIntegrality(self, count, columns, integrality):
        reply = super().changeColsIntegrality(count, columns, integrality)
        self.promoted = self.promoted or count > 0
        return reply

    def advance(self, start, budget):
        answer = super().advance(start, budget)
        self.optimal_lp = not self.promoted and answer[-1] == "Optimal"
        return answer

    def getSolution(self):
        dual = np.zeros(self.rows)
        if not self.optimal_lp or not self.transformed:
            return SimpleNamespace(dual_valid=False, row_dual=dual)
        available = 0
        for index, row in enumerate(self.input_constraints):
            try:
                value = self.model.getDualsolLinear(row)
            except (Warning, ValueError, RuntimeError):
                # Presolve can remove the row. Its multiplier is not needed
                # for validity: use zero and keep the independently scored UB.
                continue
            if np.isfinite(value) and abs(value) < 1e18:
                available += 1
                dual[index] = value
        return SimpleNamespace(dual_valid=available > 0, row_dual=dual)
