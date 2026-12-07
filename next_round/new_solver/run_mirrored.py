"""Audit paired cold-start benchmarks for mirrored perspective strengthening."""

from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from mirrored_perspective import (AGG_PREFIX, METHOD, MirroredStagePool, MirroredTailEnvelope,
                                  exact_benders, solve, weighted_tail)

from audit_exact_benders import Window, native_milp, physical_score
from common_panel import replay, write_jobs
from cross_engine import run as cross_run
from cut_dispatch import DT, ETA, PEAK_STEPS, POWER
from held_dates import later_dates
from run_prefix_direct import grouped_data, phase_jobs, prepare, run
from run_risk_redesign import summarize
from structured_cvar import TailEnvelope


def independently_calculate(window, points, net=None):
    net = window.net if net is None else net
    r, p, z = points.T
    c = (p - ETA * r) / (1. - ETA**2)
    d = c - p
    charge_reverse = np.maximum(-net * z - c, 0.)
    discharge_reverse = np.maximum(-net * (1. - z) + d, 0.)
    export = np.where(window.mode, charge_reverse + discharge_reverse, np.maximum(-net - ETA * r, 0.))
    charge_import = np.maximum((net - window.limit) * z + c, 0.)
    discharge_import = np.maximum((net - window.limit) * (1. - z) - d, 0.)
    imported = np.where(window.mode, charge_import + discharge_import,
                        np.maximum(net - window.limit + p, 0.))
    return export, imported


def random_point(window, random, pass_id):
    mode = random.uniform(0., 1., window.h) * window.mode
    if pass_id % 5 == 0:
        mode = window.mode.astype(float)
    if pass_id % 5 == 1:
        mode[:] = 0.
    charge = random.uniform(0., POWER, window.h) * mode
    discharge = random.uniform(0., POWER, window.h) * (1. - mode)
    return np.column_stack((ETA * charge - discharge / ETA, charge - discharge, mode))


def verify(main, output):
    random = np.random.default_rng(2872442)
    support_count = 0
    max_error, max_strengthening = 0., 0.
    native_rows = []
    for _, (_, _, net, time, limit) in main:
        window = Window.make(net, time, 100., limit=limit)
        pool = MirroredStagePool(window, None)
        risk = MirroredTailEnvelope(window, net, np.repeat(1. / len(net), len(net)), [0, 1], 0)
        old_risk = TailEnvelope(window, net, risk.mass, [0, 1], 0)
        points = [random_point(window, random, i) for i in range(16)]
        stage_targets = []
        risk_points = []
        for trial in points:
            export, imported = independently_calculate(window, trial)
            stage_targets.append(export.mean(axis=0) * pool.export_weight
                                 + imported.mean(axis=0) * pool.import_weight)
            true_risk = np.stack((DT * (export + imported).sum(axis=1),
                                  export[:, :PEAK_STEPS].max(axis=1)))
            encoded = np.zeros((window.h, 5))
            encoded[:, [0, 1, 4]] = trial
            values = encoded.ravel()
            data, tails = risk.evaluate(values)
            orig, _ = old_risk.evaluate(values)
            max_strengthening = max(max_strengthening, np.max(data[0][0] - orig[0][0]))
            np.testing.assert_allclose(data[0], true_risk, atol=4e-8, rtol=0.)
            assert np.max(orig[0] - data[0]) <= 5e-8
            if (trial[:, -1] == np.round(trial[:, -1])).all():
                np.testing.assert_allclose(data[0], orig[0], atol=4e-8, rtol=0.)
            tails_values = [true_risk[m, t[0]] @ t[1] for m, t in enumerate(tails)]
            risk_points.append((values, data, tails, tails_values))

        for i, trial in enumerate(points):
            stage = pool.supports(trial)
            max_error = max(max_error, np.max(np.abs(stage[:, 0] + np.einsum(
                "ij,ij->i", stage[:, 1:], trial) - stage_targets[i])))
            values, data, tails, _ = risk_points[i]
            supports = [risk.affine_support(m, t[0], t[1], values, data)
                        for m, t in enumerate(tails)]
            for j, other in enumerate(points):
                stage_value = stage[:, 0] + np.einsum("ij,ij->i", stage[:, 1:], other)
                assert np.max(stage_value - stage_targets[j]) <= 2e-8
                check_x, _, _, check_risk = risk_points[j]
                for m, (cols, slopes, intercept) in enumerate(supports):
                    assert slopes @ check_x[cols] + intercept <= check_risk[m] + 2e-8
                support_count += 3
    assert max_error < 2e-8
    assert max_strengthening > .01
    for group in grouped_data(main).values():
        panel, (site, origin, net, time, limit) = group[0]
        for h, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(net[:size, :h], time[:h], initial, limit=limit)
            reference = native_milp(window)
            assert reference.success
            for method in (AGG_PREFIX, METHOD):
                result = solve(window, budget=3., method=method)
                truth = physical_score(window, result.plan)
                np.testing.assert_allclose(truth, result.objective, atol=3e-7, rtol=0.)
                assert result.bound <= reference.fun + 1e-5
                assert truth >= reference.fun - 1e-5
                assert result.tight
                native_rows.append(dict(panel=panel, site=site, origin=origin, method=method, horizon=h,
                                        paths=size, initial=initial, reference=reference.fun,
                                        lower=result.bound, upper=truth))
    pd.DataFrame(native_rows).to_csv(output.with_name(output.stem + "_native_audit.csv"), index=False)
    print(f"{support_count} support checks, largest expected-point error {max_error:.4g}, "
          f"maximum tightened fractional energy loss {max_strengthening:.4g}, "
          f"{len(native_rows)} native-MILP brackets passed.", flush=True)


def scip_worker(task, *, feasibility=1e-8):
    from compare_scip import BASE_PARAMETERS

    sample, repeat, raw = task
    with patch.dict(BASE_PARAMETERS, {"numerics/feastol": feasibility, "numerics/dualfeastol": feasibility}):
        rows = cross_run(("SCIP", raw))
    return [dict(row, sample=sample, repeat=repeat, arm_position=order)
            for order, row in enumerate(rows, 1)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--cpus", nargs="+", type=int, default=[4, 5])
    cli.add_argument("--pilot", action="store_true")
    cli.add_argument("--verify", action="store_true")
    cli.add_argument("--new-dates", action="store_true")
    cli.add_argument("--scip", action="store_true")
    args = cli.parse_args()
    main_cases, holdout = prepare()
    replay.SOLVERS.update({name: (exact_benders, solve) for name in (AGG_PREFIX, METHOD)})
    if args.verify:
        verify(main_cases, args.out)
    schedules = [(1, .25), (2, .25), (1, 1.25)]
    if args.pilot or args.scip:
        panel = [("main", *group[i]) for group in grouped_data(main_cases).values() for i in (0, -1)]
        schedules = [(1, 2.5), (2, 2.5)] if args.scip else [(1, .25), (2, .25)]
    elif args.new_dates:
        panel, _ = later_dates(main_cases, holdout)
        assert len(panel) == 184
    else:
        panel = [("main", *case) for case in main_cases] + [("holdout", *case) for case in holdout]
    write_jobs(args.out, phase_jobs(panel, (AGG_PREFIX, METHOD), schedules),
               scip_worker if args.scip else run, args.cpus)
    summarize(args.out, baseline=AGG_PREFIX)


if __name__ == "__main__":
    main()
