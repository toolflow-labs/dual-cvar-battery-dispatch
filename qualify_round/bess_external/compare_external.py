"""Compare full and structured exact optimization on independent external paths."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bess_compute"))
from cut_dispatch import Window, extensive_solve
from path_dispatch import block_solver


@dataclass(frozen=True)
class Call:
    site: str
    day: int
    step: int
    import_cap: float
    deadline: float
    initial: float


def evaluate(inputs):
    call, panel, stamp, methods = inputs
    records=[]
    pivot=(call.day+call.step//4) % len(methods)
    methods=methods[pivot:]+methods[:pivot]
    for method in methods:
        start = perf_counter()
        window=Window.make(panel,stamp,call.initial,capacity=200.,limit=call.import_cap)
        if method.startswith("path") or method=="hull_full":
            r=block_solver(window,budget=call.deadline,method=method,start=start)
        else:
            r=extensive_solve(window,budget=call.deadline,method=method,start=start)
        elapsed=perf_counter()-start
        records.append(dict(site=call.site, day=call.day, step=call.step, mode=method,
                             physical_cap_kw=call.import_cap/50.,
                             physical_initial_kwh=call.initial/50., deadline=call.deadline,
                             observed_peak_from_forecast_kw=panel.max()/50.,
                             potentially_active=(panel.max()+100>call.import_cap),
                             strict=r.tight, elapsed_s=elapsed, reported_elapsed=r.elapsed,
                             quality_within=bool(elapsed<=call.deadline and r.tight),
                             gap=r.objective-r.bound, upper=r.objective, lower=r.bound,
                             first_power_kw=(r.plan[0,0]-r.plan[0,1])/50.,
                             rows=r.rows, columns=r.columns, solves=r.calls,
                             status=r.status))
    return records


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stride",type=int,default=4)
    cli.add_argument("--budget",type=float,default=1.25)
    cli.add_argument("--workers",type=int,default=2)
    cli.add_argument("--physical-limits",type=float,nargs="+",default=[7.068])
    cli.add_argument("--modes",nargs="+",choices=("matrix_screen","path_hull","path_hull_top","hull_full","matrix_adaptive"),default=["matrix_screen","path_hull"])
    cli.add_argument("--out",type=Path,default=HERE/"external.csv")
    args=cli.parse_args()
    panel={site:dict(np.load(HERE/f"umass_{site}.npz",allow_pickle=False)) for site in "cf"}
    deck=[
        Call(site,day,k,50.*limit,args.budget,100.)
        for limit in args.physical_limits for site in panel
        for day in range(12) for k in range(0,48,args.stride)
    ]
    payload=[(c,panel[c.site]["c4"][c.day,c.step],panel[c.site]["target"][c.day,c.step],args.modes)
             for c in deck]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i,results in enumerate(pool.map(evaluate,payload)):
            records.extend(results)
            if i % 24 == 23 or i==len(deck)-1:
                pd.DataFrame(records).to_csv(args.out,index=False)
                print(i+1,"of",len(deck),"paired decisions",flush=True)
    df=pd.DataFrame(records)
    print(df.groupby(["physical_cap_kw","site","mode"]).agg(
        n=("step","size"),stable=("quality_within","sum"),
        p50_ms=("elapsed_s",lambda x: round(1000*x.median(),2)),
        p95_ms=("elapsed_s",lambda x: round(1000*x.quantile(.95),2)),
        p99_ms=("elapsed_s",lambda x: round(1000*x.quantile(.99),2))).to_string())


if __name__=="__main__":
    main()
