"""Check the realized 24-hour cumulative tail against aggregation start time."""
from argparse import ArgumentParser
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restricted_io import private_path

import pandas as pd

from summarize_operations import read_and_audit
from tail_metrics import empirical_cvar


def analyze(steps):
    data = read_and_audit(steps)
    data = data.loc[data.policy.isin(["dual", "peak"])].copy()
    data["loss_kwh"] = data["export_kwh"] + data["import_excess_kwh"]
    local = data.timestamp.dt.tz_localize(None)
    keys = ["power_kw", "capacity_kwh"]
    results = []
    for hour in (0, 6, 12, 18):
        data["window"] = (local - pd.Timedelta(hours=hour)).dt.normalize()
        windows = data.groupby(keys + ["policy", "window"]).loss_kwh.agg(["size", "sum"])
        losses = windows.loc[windows["size"].eq(48), "sum"].unstack("policy")
        assert losses.notna().all().all()
        for (power, capacity), pair in losses.groupby(level=keys):
            peak = float(empirical_cvar(pair.peak, 0.95))
            dual = float(empirical_cvar(pair.dual, 0.95))
            results.append({
                "start_hour": hour, "power_kw": power, "capacity_kwh": capacity,
                "paired_complete_windows": len(pair),
                "peak_only_cvar95_kwh": peak, "dual_cvar95_kwh": dual,
                "dual_minus_peak_kwh": dual - peak,
            })
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("steps", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    analyze(private_path(args.steps)).to_csv(private_path(args.output), index=False)
