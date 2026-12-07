"""Replicate the frozen battery formulations with SCIP as the independent LP/MIP engine."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import highspy
import numpy as np
import pandas as pd
import pyscipopt
from pyscipopt import Expr, Model
from pyscipopt.scip import Term


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "advance_round/robustness"), str(ROOT / "qualify_round/bess_compute")]

import cut_dispatch
import path_dispatch
import lazy_marginal
from scenario_scale import DATES, choose_paths, complete_series, physical_score


HIGHS_SERIALIZER = cut_dispatch.highs_model
SOLVERS = {
    "matrix_binary": (cut_dispatch.extensive_solve, "matrix_mip"),
    "matrix_adaptive": (cut_dispatch.extensive_solve, "matrix_adaptive"),
    "path_hull": (path_dispatch.block_solver, "path_hull"),
    "both_lazy": (lazy_marginal.lazy_hull, None),
}
SINGLE_THREAD = {"parallel/maxnthreads": 1, "lp/threads": 1}
BASE_PARAMETERS = {
    **SINGLE_THREAD,
    "randomization/randomseedshift": 2026,
    "numerics/feastol": 1e-8,
    "numerics/dualfeastol": 1e-8,
    "limits/gap": 0.0,
    "limits/absgap": 0.0,
}


class ScipBackend:
    """Expose model-load, augment and promote operations used by the frozen methods."""

    def __init__(self):
        self.model = Model()
        self.model.hideOutput()
        for name, value in BASE_PARAMETERS.items():
            self.model.setParam(name, value)
        self.variables = []
        self.terms = []
        self.rows = 0
        self.last_start = None
        self.transformed = False

    def passModel(self, lp):
        # HiGHS writes the original sparse matrix to standard MPS. It never solves.
        writer = HIGHS_SERIALIZER()
        if writer.passModel(lp) != highspy.HighsStatus.kOk:
            raise RuntimeError("HiGHS could not serialize original matrix")
        with TemporaryDirectory(prefix="battery-scip-") as tmp:
            filename = str(Path(tmp) / "model.mps")
            status = writer.writeModel(filename)
            if status == highspy.HighsStatus.kError or not Path(filename).is_file():
                raise RuntimeError("MPS export failed")
            self.model.readProblem(filename)
        self.variables = sorted(self.model.getVars(), key=lambda x: int(x.name[1:]))
        assert len(self.variables) == lp.num_col_ and self.model.getNConss() == lp.num_row_
        assert abs(self.model.getObjoffset() - lp.offset_) < 5e-9
        self.terms = [Term(variable) for variable in self.variables]
        self.rows = lp.num_row_
        return highspy.HighsStatus.kOk

    def setOptionValue(self, name, value):
        # SCIP runs one common default policy for presolve and LP algorithm.
        # Original HiGHS-specific phase options deliberately have no mapping.
        assert name in {"simplex_strategy", "solver", "presolve"}

    def getNumCol(self):
        return len(self.variables)

    def getNumRow(self):
        return self.rows

    def original(self):
        if self.transformed:
            self.model.freeTransform()
            self.transformed = False

    def addCols(self, count, costs, lows, highs, nnz, starts, indexes, values):
        assert nnz == 0
        self.original()
        for objective, lower, upper in zip(costs, lows, highs, strict=True):
            variable = self.model.addVar(
                name=f"x{len(self.variables)}", obj=float(objective),
                lb=float(lower) if np.isfinite(lower) else None,
                ub=float(upper) if np.isfinite(upper) else None,
            )
            self.variables.append(variable)
            self.terms.append(Term(variable))
        return highspy.HighsStatus.kOk

    def addRows(self, count, lows, highs, nnz, starts, indexes, values):
        self.original()
        for row, (lower, upper) in enumerate(zip(lows, highs, strict=True)):
            left, right = starts[row:row + 2]
            expression = Expr({
                self.terms[column]: float(value)
                for column, value in zip(indexes[left:right], values[left:right], strict=True)
            })
            if lower == upper:
                self.model.addCons(expression == float(lower))
            elif np.isposinf(upper):
                self.model.addCons(expression >= float(lower))
            elif np.isneginf(lower):
                self.model.addCons(expression <= float(upper))
            else:
                self.model.addCons(float(lower) <= expression <= float(upper))
        self.rows += count
        return highspy.HighsStatus.kOk

    def changeColsIntegrality(self, count, columns, integrality):
        self.original()
        assert all(mode == int(highspy.HighsVarType.kInteger) for mode in integrality)
        for index in columns:
            self.model.chgVarType(self.variables[index], "B")

    def setSolution(self, count, columns, values):
        self.last_start = (columns, values)

    def advance(self, start, budget):
        if perf_counter() - start >= budget:
            return None, -np.inf, 0., "Time budget exhausted before solve"
        self.original()
        if self.last_start is not None:
            columns, values = self.last_start
            candidate = self.model.createPartialSol()
            for column, value in zip(columns, values, strict=True):
                self.model.setSolVal(candidate, self.variables[column], float(value))
            self.model.addSol(candidate, free=True)
            self.last_start = None
        left = budget - (perf_counter() - start)
        if left <= .0002:
            return None, -np.inf, 0., "Time budget exhausted before solve"
        # SCIP resets solving time on freeTransform; include preparation in actual stopwatch.
        self.model.setParam("limits/time", left)
        solve_start = perf_counter()
        self.model.optimize()
        spent = perf_counter() - solve_start
        self.transformed = True
        status = str(self.model.getStatus())
        solution = self.model.getBestSol() if self.model.getNSols() > 0 else None
        values = None
        if solution is not None:
            try:
                values = np.fromiter(
                    (self.model.getSolVal(solution, col) for col in self.variables),
                    dtype=float, count=len(self.variables),
                )
            except Warning:
                # The 6.0 wrapper can expose a stale pointer after an interruption
                # in presolve. Leave the outer physically checked incumbent unchanged.
                if status != "timelimit":
                    raise
        lower = self.model.getDualbound()
        lower = lower if np.isfinite(lower) and abs(lower) < 1e19 else -np.inf
        info = SimpleNamespace(valid=True, mip_dual_bound=lower, objective_function_value=lower)
        return values, info, spent, "Optimal" if status == "optimal" else status


def select_engine(engine):
    if engine == "highs":
        return
    for module in (cut_dispatch, path_dispatch, lazy_marginal):
        module.highs_model = ScipBackend
        module.elapsed_run = lambda solver, start, budget: solver.advance(start, budget)


@dataclass(frozen=True)
class Case:
    group: str
    site: str
    origin: str
    paths: np.ndarray
    times: np.ndarray
    initial: float


def fixtures(panel):
    for site in "cf":
        series = complete_series(site)
        issue = ((1, 17), (5, 35)) if panel == "long_probe" else ((1, 17), (3, 35), (5, 17), (6, 35))
        for index, slot in issue:
            _, _, trajectories, times, origin = choose_paths(series, DATES[index], slot)
            stamp = str(series.index[origin])
            if panel == "short":
                for horizon, count, soc in ((8, 24, 40.), (12, 50, 150.)):
                    yield Case("exact_short", site, stamp, trajectories[:count, :horizon], times[:horizon], soc)
            elif panel in {"long", "long_probe"}:
                for count in (100, 400, 800):
                    yield Case("published_inputs", site, stamp, trajectories[:count], times, 100.)
            else:
                assert panel == "mini"
                yield Case("smoke", site, stamp, trajectories[:50, :12], times[:12], 100.)
                break


def run(arm, case, budget):
    method, frozen_name = SOLVERS[arm]
    start = perf_counter()
    window = cut_dispatch.Window.make(case.paths, case.times, case.initial, 200., 85.)
    options = dict(start=start, budget=budget)
    if frozen_name is not None:
        options["method"] = frozen_name
    result = method(window, **options)
    wall = perf_counter() - start
    score = physical_score(window, result.plan)
    assert abs(score - result.objective) <= 1e-7
    return dict(
        site=case.site, origin=case.origin, paths=len(case.paths), horizon=window.h,
        group=case.group, initial_soc=case.initial, method=arm, budget_s=budget, wall_s=wall,
        solver_s=result.solver_seconds, timed_certificate=result.tight and wall <= budget,
        certificate_at_return=result.tight, best_upper=result.objective, best_lower=result.bound,
        absolute_gap=result.objective-result.bound, calls=result.calls, columns=result.columns,
        rows=result.rows, active_paths=result.cuts, status=result.status,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=["scip", "highs"], default="scip")
    parser.add_argument("--panel", choices=["mini", "short", "long", "long_probe"], required=True)
    parser.add_argument("--budget", type=float, required=True)
    parser.add_argument("--methods", choices=tuple(SOLVERS), nargs="+",
                        default=["matrix_binary", "matrix_adaptive", "path_hull", "both_lazy"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Keep the already completed paired windows.")
    args = parser.parse_args()
    version = HIGHS_SERIALIZER().version()
    if args.engine == "scip":
        probe = Model()
        parts = (probe.getMajorVersion(), probe.getMinorVersion(), probe.getTechVersion())
        version = ".".join(map(str, parts))
        print(f"PySCIPOpt {pyscipopt.__version__}; SCIP {version}", flush=True)
    select_engine(args.engine)
    methods = args.methods[:]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    prior = []
    if args.resume and args.out.exists():
        prior = list(csv.DictReader(args.out.open(newline="")))
        assert len(prior) % len(methods) == 0
    with args.out.open("a" if prior else "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=prior[0].keys()) if prior else None
        for i, case in enumerate(fixtures(args.panel)):
            if i * len(methods) < len(prior):
                matched = prior[i * len(methods):(i + 1) * len(methods)]
                assert [x["method"] for x in matched] == methods
                assert all(x["site"] == case.site and x["origin"] == case.origin
                           and int(x["horizon"]) == len(case.times)
                           and int(x["paths"]) == len(case.paths) for x in matched)
                methods.append(methods.pop(0))
                continue
            output = [run(arm, case, args.budget) for arm in methods]
            methods.append(methods.pop(0))
            best_upper = min(row["best_upper"] for row in output)
            best_lower = max(row["best_lower"] for row in output)
            if best_lower > best_upper + 1e-4:
                raise ArithmeticError(f"Independent lower exceeds common physical upper: {output}")
            for record in output:
                row = dict(engine=args.engine, engine_version=version,
                           common_upper=best_upper, common_lower=best_lower, **record)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
            file.flush()
            print(case.site, case.origin, len(case.paths), len(case.times),
                  [(r["method"], round(r["wall_s"], 4), r["timed_certificate"], r["status"])
                   for r in output], flush=True)


if __name__ == "__main__":
    main()
