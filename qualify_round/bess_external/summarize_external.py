"""Check common certificate intersections and summarize all external runs."""
from pathlib import Path

import numpy as np
import pandas as pd


HERE=Path(__file__).resolve().parent


def audit(frame):
    keys=["physical_cap_kw","site","day","step"]
    bounds=frame.groupby(keys).agg(lower=("lower","max"),upper=("upper","min"))
    if (bounds.lower>bounds.upper+2.0e-5).any():
        raise ValueError("A paired original-objective certificate interval is disjoint")
    stats = frame.groupby(["physical_cap_kw","site","mode"]).agg(
        decisions=("step","size"),
        certified_within=("quality_within","sum"),
        computational_seconds=("elapsed_s","sum"),
        median_ms=("elapsed_s",lambda t: 1000*t.median()),
        p95_ms=("elapsed_s",lambda t: 1000*t.quantile(.95)),
        p99_ms=("elapsed_s",lambda t: 1000*t.quantile(.99)))
    wide=frame.set_index([*keys,"mode"])[["elapsed_s","quality_within"]].unstack()
    comparisons=[]
    for opponent in [a for a in frame["mode"].unique() if a!="path_hull"]:
        joint=wide[wide.quality_within.path_hull.astype(bool)&wide.quality_within[opponent].astype(bool)]
        ratio=(joint.elapsed_s[opponent]/joint.elapsed_s.path_hull).astype(float)
        med=ratio.groupby(level=[0,1]).median()
        count=ratio.groupby(level=[0,1]).size()
        for idx in med.index:
            comparisons.append(dict(physical_cap_kw=idx[0],site=idx[1],other=opponent,
                                    jointly_certified=count.loc[idx],
                                    paired_time_ratio_median=med.loc[idx]))
    return stats,pd.DataFrame(comparisons),len(bounds)


def main():
    for path in sorted(HERE.glob("external_*.csv")):
        if not path.name.startswith(("external_paired","external_same")):
            continue
        frame=pd.read_csv(path)
        stats,paired,count=audit(frame)
        print(path.name,count,"overlapping mathematical certificate intervals checked")
        print(stats.round(4).to_string())
        print(paired.round(4).to_string(index=False))
        stats.to_csv(path.with_name(path.stem+"_summary.tsv"),sep="\t")
        paired.to_csv(path.with_name(path.stem+"_paired.tsv"),sep="\t",index=False)


if __name__=="__main__":
    main()
