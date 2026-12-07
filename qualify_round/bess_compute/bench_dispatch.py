"""Paired late/certified windows on the archived normal, scaled and stress panels."""

from __future__ import annotations
import argparse
from itertools import cycle
from pathlib import Path
import platform
import time

import highspy
import numpy as np
import pandas as pd


from cut_dispatch import PREVIOUS, Window, solve as direct, ABS_TOL, REL_TOL
from path_dispatch import block_solver
from certified_solvers import solve as old

METHODS = ('matrix_screen', 'path_blocks', 'path_blocks_top', 'old_screen', 'old_shift', 'compiled_full')


def shifted(plan):
    if plan is None:
        return None
    return np.vstack((plan[1:], [0., 0., plan[-1, 2]]))


def run(preset, modes, limit, stride):
    panel = np.load(PREVIOUS / 'panel/site2.npz', allow_pickle=False)
    stress = np.load(PREVIOUS / 'stress/inputs.npz', allow_pickle=False)
    sample = pd.concat([pd.read_csv(f) for f in sorted((PREVIOUS / 'replay_shift').glob('day_*.csv'))])
    held = sample[sample.method == 'screen'].set_index(['day', 'step']).before_kwh
    if preset in {'regular', 'active'}:
        indices = [(day, step, None) for day in range(12) for step in range(0, 48, stride)]
    elif preset == 'scale':
        indices = [(day, int(step), k) for day in range(12) for k, step in enumerate(panel['extra_step'])]
    elif preset == 'stress':
        indices = [(int(k), 0, None) for k in range(len(stress['initial']))]
    else:
        raise ValueError(preset)
    counters = cycle(range(len(modes)))
    last_plan, previous_day = None, -1
    for day, step, extra in indices:
        if day != previous_day:
            last_plan = None
        previous_day = day
        cap = 200.
        if preset == 'stress':
            net = stress['c4'][day]
            stamps = stress['target'][day]
            initial = stress['initial'][day]
            cap = 100.
        else:
            stamps = panel['target'][day, step]
            net = panel['c4'][day, step]
            initial = held.loc[day, step] if preset == 'regular' else 100.
        if preset == 'scale':
            net = np.vstack([net, panel['c4_extra'][day, extra]])
        # This arm is an explicitly simulated constrained import scenario. It is not evidence of field activation.
        import_limit = 85. if preset == 'active' else 353.4
        pending_hint = shifted(last_plan) if preset == 'regular' and stride == 1 else None
        offset = next(counters)
        records = []
        for method in modes[offset:] + modes[:offset]:
            if method in {'old_screen', 'old_shift'}:
                if preset == 'active':
                    raise ValueError("The archived old solver uses a fixed 353.4kW import limit")
                result = old(net, stamps, initial, method=method.split('_')[1], time_limit=limit,
                             capacity=cap, seed_plan=pending_hint)
                objective, bound, elapsed, seconds = result.objective, result.lower, result.elapsed, result.solver_seconds
                calls, cols, rows, status, work = result.calls, None, None, result.status, None
            else:
                start = time.perf_counter()
                window = Window.make(net, stamps, initial, capacity=cap, limit=import_limit)
                if method in {'path_blocks', 'path_blocks_top', 'compiled_full', 'path_hull', 'path_hull_top', 'hull_full', 'path_split'}:
                    result = block_solver(window, hint=pending_hint, budget=limit, method=method, start=start)
                else:
                    result = direct(net, stamps, initial, method=method, budget=limit, hint=pending_hint,
                                    capacity=cap, limit=import_limit)
                objective, bound, elapsed, seconds = result.objective, result.bound, result.elapsed, result.solver_seconds
                calls, cols, rows, status, work = result.calls, result.columns, result.rows, result.status, result.cuts
                if method == 'matrix_screen':
                    last_plan = result.plan
            b = result.plan[0, 0] - result.plan[0, 1]
            records.append(dict(preset=preset, day=day, step=step, method=method, paths=len(net),
                                import_limit_kw=import_limit, initial_kwh=initial, deadline_s=limit,
                                deadline_met=elapsed <= limit, first_grid_battery_kw=b, objective=objective,
                                lower_bound=bound, gap=objective-bound,
                                certified=objective-bound <= max(ABS_TOL, REL_TOL * abs(objective)) + 3e-6,
                                elapsed_s=elapsed, solver_s=seconds, solves=calls, columns=cols, rows=rows,
                                active_paths_or_cuts=work, status=status))
        yield records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--preset', choices=('regular', 'scale', 'stress', 'active'), default='regular')
    parser.add_argument('--methods', nargs='+', default=METHODS[:4])
    parser.add_argument('--budget', type=float, default=1.25)
    parser.add_argument('--stride', type=int, default=1)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print('HiGHS', highspy.Highs().version(), platform.python_version(), args.preset, args.methods)
    for i, records in enumerate(run(args.preset, tuple(args.methods), args.budget, args.stride)):
        pd.DataFrame(records).to_csv(args.out, index=False, mode='w' if i == 0 else 'a', header=i == 0)
        if i % 24 == 0:
            print(i, 'windows passed through all methods', flush=True)


if __name__ == '__main__':
    main()
