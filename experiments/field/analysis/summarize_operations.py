"""Independently audit a private rolling replay and export aggregate tables."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restricted_io import private_path

import numpy as np
import pandas as pd

ENERGY_STEP = 0.5
ETA = 0.95
POLICIES = ["cumulative", "peak", "dual"]


def read_and_audit(folder):
    frames = [pd.read_csv(x) for x in sorted(folder.glob("steps_*.csv"))]
    if len(frames) != len(POLICIES):
        raise ValueError(f"Expected three battery/policy paths, found {len(frames)}")
    data = pd.concat(frames, ignore_index=True)
    assert data.power_kw.eq(50.).all() and data.capacity_kwh.eq(100.).all()
    assert set(data["policy"]) == set(POLICIES)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True).dt.tz_convert("Asia/Shanghai")
    keys = ["power_kw", "capacity_kwh", "policy"]
    assert not data.duplicated(["timestamp", *keys]).any()
    by_time = data.groupby("timestamp", sort=False)
    for field in ["pre_dispatch_kw", "threshold_kw", "scenario_fingerprint", "dispatch_reset"]:
        assert by_time[field].nunique(dropna=False).eq(1).all(), field
    assert by_time.size().eq(len(POLICIES)).all()
    power = data["power_kw"]
    caps = data["capacity_kwh"]
    assert data.month.eq(data.timestamp.dt.month).all()
    assert data["charge_kw"].between(0, power + 2e-5).all()
    assert data["discharge_kw"].between(0, power + 2e-5).all()
    assert np.minimum(data.charge_kw, data.discharge_kw).le(1e-7).all()
    assert data["soc_after_kwh"].between(.1 * caps - 2e-5, .9 * caps + 2e-5).all()
    assert data["soc_before_kwh"].between(.1 * caps - 2e-5, .9 * caps + 2e-5).all()
    np.testing.assert_allclose(data.post_dispatch_kw,
                               data.pre_dispatch_kw + data.charge_kw - data.discharge_kw,
                               atol=3e-8, rtol=0)
    np.testing.assert_allclose(data.soc_after_kwh, data.soc_before_kwh + ENERGY_STEP * (
        ETA * data.charge_kw - data.discharge_kw / ETA), atol=2e-6, rtol=0)
    np.testing.assert_allclose(data.export_kw, (-data.post_dispatch_kw).clip(lower=0), atol=3e-8, rtol=0)
    np.testing.assert_allclose(data.export_kwh, data.export_kw * ENERGY_STEP, atol=3e-8, rtol=0)
    for _, rows in data.groupby(keys):
        ordered = rows.sort_values("timestamp")
        contiguous = ordered.timestamp.diff().eq(pd.Timedelta(minutes=30))
        assert ordered.dispatch_reset.eq(~contiguous).all()
        np.testing.assert_allclose(ordered.soc_before_kwh[contiguous],
                                   ordered.soc_after_kwh.shift()[contiguous], rtol=0, atol=2e-6)
        np.testing.assert_allclose(ordered.soc_before_kwh[~contiguous],
                                   ordered.capacity_kwh[~contiguous] * .5, rtol=0, atol=2e-6)
    raw = data.drop_duplicates("timestamp").copy()
    raw["power_kw"], raw["capacity_kwh"], raw["policy"] = 0, 0, "no_battery"
    raw["export_kw"] = (-raw.pre_dispatch_kw).clip(lower=0)
    raw["export_kwh"] = raw.export_kw * ENERGY_STEP
    raw["import_excess_kwh"] = (raw.pre_dispatch_kw - raw.threshold_kw).clip(lower=0) * ENERGY_STEP
    raw["charge_kwh"], raw["discharge_kwh"] = 0., 0.
    raw["charge_kw"], raw["discharge_kw"] = 0., 0.
    raw["soc_after_pct"], raw["soc_after_kwh"], raw["soc_before_kwh"] = np.nan, np.nan, np.nan
    raw["scenario_fingerprint"] = ""
    raw["certificate"] = False
    raw["status"] = "observed"
    raw["post_dispatch_kw"] = raw.pre_dispatch_kw
    data = pd.concat([data, raw], ignore_index=True)
    data["parent_month"] = data["month"]
    return data


def aggregate(data):
    keys = ["power_kw", "capacity_kwh", "policy", "month"]
    x = pd.concat([data, data.assign(month=0)], ignore_index=True)
    x["date"] = x.timestamp.dt.normalize()
    agg = x.groupby(keys).agg(
        valid_slots=("timestamp", "size"), peak_export_kw=("export_kw", "max"),
        export_kwh=("export_kwh", "sum"), import_excess_kwh=("import_excess_kwh", "sum"),
        charged_kwh=("charge_kwh", "sum"), discharged_kwh=("discharge_kwh", "sum"),
        certified=("certificate", "sum"), forecast_issues=("scenario_fingerprint", "count"),
        max_charge_kw=("charge_kw", "max"), max_discharge_kw=("discharge_kw", "max"),
        min_soc_pct=("soc_after_pct", "min"), max_soc_pct=("soc_after_pct", "max"),
    )
    agg["forecast_issues"] = x.assign(has_path=x.scenario_fingerprint.fillna("").ne("")).groupby(keys).has_path.sum()
    valid = x.groupby(keys + ["date"]).timestamp.size().eq(48)
    daily = x.groupby(keys + ["date"]).export_kw.max().loc[valid]
    agg["median_complete_day_peak_kw"] = daily.groupby(level=[0, 1, 2, 3]).median()
    return agg.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.folder = private_path(args.folder)
    args.out = private_path(args.out)
    frame = read_and_audit(args.folder)
    metrics = aggregate(frame)
    metrics.to_csv(args.out, index=False)
    print(metrics.loc[metrics.month.eq(0)].to_string(index=False))
