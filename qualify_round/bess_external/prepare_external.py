"""Prepare same-clock empirical path ensembles from genuinely independent UMass data.

Every path's complete historical realization ends before its forecast origin.
Power is mapped by a common per-unit scale to the archived 100 kW / 200 kWh
optimizer. Physical interpretation of a panel is 2 kW / 4 kWh.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SCALE = 50.0
HORIZON = 48
LOOKBACK = 4
PATHS = 100
DAYS = 12
MIN_PAST_DAYS = 150


def source(site):
    return ROOT/"topic_completion"/"export_transfer"/"data"/f"umass_{site}.csv.gz"


def complete_series(site):
    frame = pd.read_csv(source(site), parse_dates=["timestamp"]).set_index("timestamp")
    values = (frame.load_kw-frame.pv_kw).resample("30min").agg(["mean","count"])
    return values["mean"].where(values["count"].eq(30)).sort_index()


def forecast(site):
    n = complete_series(site)
    value = n.to_numpy()
    windows = np.lib.stride_tricks.sliding_window_view(value, LOOKBACK + HORIZON)
    start = np.arange(LOOKBACK,len(n)-HORIZON+1)
    complete = np.isfinite(windows).all(axis=1)
    date_candidates = []
    for slot in start[complete]:
        if n.index[slot].hour or n.index[slot].minute:
            continue
        if slot < 48*MIN_PAST_DAYS:
            continue
        if complete[slot-LOOKBACK:slot-LOOKBACK+48].all() and slot+2*HORIZON < len(n):
            date_candidates.append(slot)
    assert len(date_candidates)>=DAYS
    selected = np.array(date_candidates)[np.linspace(0,len(date_candidates)-1,DAYS).round().astype(int)]

    by_phase = {j:start[complete & ((start%48)==j)] for j in range(48)}
    net = np.empty((DAYS,48,PATHS,HORIZON))
    target = np.empty((DAYS,48,HORIZON),dtype="datetime64[ns]")
    realized = np.empty((DAYS,48))
    ledger = []
    for d, beginning in enumerate(selected):
        for h in range(48):
            now = int(beginning+h)
            stamp = n.index[now]
            candidates = by_phase[now%48]
            past = candidates[candidates+HORIZON<=now]
            past = past[-180:]
            assert len(past)>=PATHS
            lagged = windows[past-LOOKBACK,:LOOKBACK]
            current = windows[now-LOOKBACK,:LOOKBACK]
            # Prefer recent-shape analogs at the same time of day, with a light
            # calendar penalty. No target-day values enter this distance.
            scale = max(0.2, float(np.quantile(abs(lagged),0.75)))
            weights = np.array([0.15,0.20,0.25,0.40])
            distance = np.abs(lagged-current) @ weights / scale
            distance += 0.07*(n.index[past].dayofweek//5 != stamp.dayofweek//5)
            order = np.argsort(distance, kind="stable")[:PATHS]
            selected_history = past[order]
            paths = windows[selected_history-LOOKBACK,LOOKBACK:]
            assert (selected_history + HORIZON - 1 < now).all()
            net[d,h] = SCALE*paths
            target[d,h] = n.index[now:now+HORIZON].to_numpy()
            realized[d,h] = value[now]*SCALE
            ledger.append(dict(site=site,rep=d,step=h,origin=stamp,
                               earliest_history=n.index[selected_history.min()],
                               last_history_read=n.index[selected_history.max()+HORIZON-1],
                               observed_last_input=n.index[now-1],
                               unique_paths=len(np.unique(paths,axis=0)),
                               negative_any=bool(np.min(paths)<0),
                               net_peak=float(np.max(paths)*SCALE)))
    stamps = n.index[selected].to_numpy()
    np.savez_compressed(HERE/f"umass_{site}.npz", c4=net, target=target, actual=realized,
                        date=stamps, scale=np.array(SCALE))
    pd.DataFrame(ledger).to_csv(HERE/f"umass_{site}_issuance.csv",index=False)
    print(site,net.shape,stamps[0],stamps[-1],
          "negative windows",sum(row["negative_any"] for row in ledger),
          "max normalized net",net.max(),flush=True)


if __name__ == "__main__":
    for s in ("c","f"):
        forecast(s)
