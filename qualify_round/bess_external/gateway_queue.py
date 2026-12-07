"""Counterfactual one-core admission batches for exact certified schedules.

All tasks in a batch arrive together. External Australian and US measured
forecast paths are arranged into virtual equal-size batches. This is a
controlled queue benchmark, independent of claims about any operator deadline.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"bess_compute"))
from cut_dispatch import Window, extensive_solve
from path_dispatch import block_solver


def panel_decks():
    return {
        "au": dict(np.load(ROOT/"sci_ready/fast_scheduling/panel/site2.npz",allow_pickle=False)),
        "c": dict(np.load(HERE/"umass_c.npz",allow_pickle=False)),
        "f": dict(np.load(HERE/"umass_f.npz",allow_pickle=False)),
    }


def sequence(panels, trial, size):
    rng=np.random.default_rng(20261206+trial)
    # Random order is frozen across arms. Each site has the same expected representation.
    source = np.tile(np.array(sorted(panels)),int(np.ceil(size/len(panels))))[:size]
    days = rng.integers(0,12,size=size)
    steps = rng.integers(0,48,size=size)
    queue = []
    for site,day,step in zip(source,days,steps,strict=True):
        ctx=panels[site]
        limit=353.4
        queue.append((site,day,step,ctx["c4"][day,step],ctx["target"][day,step],limit))
    rng.shuffle(queue)
    return queue


def run_batch(queue, method, per_job, batch, size):
    whole=perf_counter()
    rows=[]
    for i,(site,day,step,net,target,limit) in enumerate(queue):
        start=perf_counter()
        w=Window.make(net,target,100.,capacity=200.,limit=limit)
        if method.startswith("path"):
            result=block_solver(w,budget=per_job,method=method,start=start)
        else:
            result=extensive_solve(w,budget=per_job,method=method,start=start)
        finish=perf_counter()
        rows.append(dict(batch=batch,size=size,task=i,method=method,site=site,
                         day=day,step=step,call_elapsed=finish-start,
                         queue_elapsed=finish-whole,certified=bool(result.tight),
                         gap=result.objective-result.bound,upper=result.objective,lower=result.bound))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes",type=int,nargs="+",default=[24,48,96])
    p.add_argument("--repeats",type=int,default=6)
    p.add_argument("--per-job",type=float,default=.5)
    p.add_argument("--out",type=Path,default=HERE/"queue.csv")
    args=p.parse_args()
    panels=panel_decks()
    results=[]
    choices=("matrix_screen","path_hull")
    for size in args.sizes:
        for i in range(args.repeats):
            tasks=sequence(panels,i,size)
            for method in choices[::1 if i%2==0 else -1]:
                results.extend(run_batch(tasks,method,args.per_job,i,size))
            pd.DataFrame(results).to_csv(args.out,index=False)
            print(size,i+1,"completed",flush=True)
    summary=pd.DataFrame(results)
    for t in (1.,2.,5.,10.):
        summary[f"by_{t:g}s"]=(summary.queue_elapsed<=t)&summary.certified
    grouped=summary.groupby(["size","batch","method"])[["by_1s","by_2s","by_5s","by_10s","certified"]].sum()
    grouped["completion_s"]=summary.groupby(["size","batch","method"]).queue_elapsed.max()
    grouped.to_csv(args.out.with_name("queue_summary.csv"))
    print(grouped.groupby(["size","method"]).median().to_string())


if __name__ == "__main__":
    main()
