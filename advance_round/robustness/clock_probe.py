"""Trace HiGHS internal clock and real wall time after model updates."""
from pathlib import Path
from time import perf_counter

import pandas as pd

from scenario_scale import choose_paths, complete_series, INITIAL, LIMIT, Window
import cut_dispatch
import path_dispatch

HERE = Path(__file__).resolve().parent
ORIGINAL = cut_dispatch.elapsed_run


def main():
    data = complete_series("f")
    _, _, panels, targets, _ = choose_paths(data, "2016-08-01", 17)
    trace = []
    for n in (400, 800):
        for budget in (1.25, 5.):
            window = Window.make(panels[:n], targets, INITIAL, limit=LIMIT)
            for method in ("path_hull", "matrix_adaptive"):
                started = perf_counter()
                calls = []
                def monitor(solver, start, t_limit):
                    wall_before = perf_counter() - start
                    clock_before = solver.getRunTime()
                    answer = ORIGINAL(solver, start, t_limit)
                    clock_after = solver.getRunTime()
                    info = answer[1]
                    calls.append(dict(
                        method=method, N=n, call=len(calls) + 1, wall_budget=budget,
                        begin_wall=wall_before, end_wall=perf_counter() - start,
                        run_wall=answer[2], internal_before=clock_before, internal_after=clock_after,
                        option_time_limit=solver.getOptionValue("time_limit")[1],
                        solver_mode=solver.getOptionValue("solver")[1],
                        presolve=solver.getOptionValue("presolve")[1],
                        dual_bound_valid=getattr(info, "valid", False),
                        mip_nodes=getattr(info, "mip_node_count", None),
                        status=answer[3],
                    ))
                    return answer

                cut_dispatch.elapsed_run = monitor
                path_dispatch.elapsed_run = monitor
                f = path_dispatch.block_solver if method == "path_hull" else cut_dispatch.extensive_solve
                try:
                    result = f(window, method=method, budget=budget, start=started)
                finally:
                    cut_dispatch.elapsed_run = ORIGINAL
                    path_dispatch.elapsed_run = ORIGINAL
                for record in calls:
                    record.update(return_wall=result.elapsed, tight=result.tight, final_status=result.status)
                trace.extend(calls)
    pd.DataFrame(trace).to_csv(HERE / "clock_probe.csv", index=False)
    print(pd.DataFrame(trace).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
