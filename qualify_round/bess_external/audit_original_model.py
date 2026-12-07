"""Independent full-native-binary crosscheck on short equal-input risk instances."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bess_compute"))
from cut_dispatch import Window, ETA, DT, POWER
from path_dispatch import block_solver
from followup_mipspeed.modes import solve as native


def emitted_trajectory(window, answer):
    c,d,e=answer.plan.T
    assert min(c.min(),d.min())>=-1e-7
    assert max(c.max(),d.max())<=POWER+1e-6
    assert np.max(c*d)<1e-7
    assert np.max(abs(e-(window.initial+DT*np.cumsum(ETA*c-d/ETA))))<=2e-7
    assert e.min()>=0.1*window.capacity-1e-6
    assert e.max()<=0.9*window.capacity+1e-6
    assert abs(answer.objective-window.base_cost(answer.plan))<=1e-6


def main():
    rng=np.random.default_rng(716066)
    timestamps=pd.date_range("2024-04-15 16:00",periods=8,freq="30min").to_numpy()
    categories=(
        ("mixed", -90.,250., 100.),
        ("active_import", 50.,470., 50.),
        ("active_export", -150.,30., 160.),
        ("almost_full", -15.,50., 179.9),
        ("almost_empty", -60.,150., 20.1),
        ("duplicate_nonuniform_masses", -70.,450., 125.),
    )
    out=[]
    for name,lo,hi,e in categories:
        for index in range(4):
            scenarios=rng.uniform(lo,hi,size=(8+index,8))
            if name.startswith("duplicate"):
                scenarios=np.repeat(scenarios,rng.integers(1,5,len(scenarios)),axis=0)
            window=Window.make(scenarios,timestamps,e,capacity=200.,limit=353.4)
            ref=native(scenarios,timestamps,e,method="full",time_limit=12.,gap=1e-9,abs_gap=1e-7)
            assert ref.certified, (name,index)
            for method in ("path_hull","path_hull_top","hull_full"):
                result=block_solver(window,method=method,budget=8.)
                emitted_trajectory(window,result)
                assert result.bound<=ref.objective+5e-6
                assert result.objective>=ref.lower_bound-5e-6
                assert result.tight and ref.certified, (name,index,method,result)
                out.append(dict(test=name,instance=index,method=method,candidate_upper=result.objective,
                                candidate_lower=result.bound,native_objective=ref.objective,
                                native_lower=ref.lower_bound,paths=len(scenarios),steps=len(timestamps)))
    table=pd.DataFrame(out)
    table.to_csv(HERE/"native_binary_audit.csv",index=False)
    print("Audited",len(table),"candidate certificates against full native binary models.")


if __name__=="__main__":
    main()
