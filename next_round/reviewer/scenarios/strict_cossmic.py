"""Audit and benchmark CoSSMic using original provider interpolation flags."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from panel import (
    AnalogHistory, HORIZON, POWER_SCALE, SOFT_IMPORT, TARGET_SLOTS, hash_array,
)

HERE = Path(__file__).resolve().parent
SITES = ("residential3", "residential6")
SIZES = (100, 400, 800)
URL = ("https://data.open-power-system-data.org/household_data/2020-04-15/"
       "household_data_15min_singleindex.csv")


def channels(site):
    return [f"DE_KN_{site}_{key}" for key in ("grid_import", "grid_export", "pv")]


def load(source):
    fields = ["utc_timestamp", "interpolated"] + sum([channels(site) for site in SITES], [])
    data = pd.read_csv(source, usecols=fields).loc[:, fields]
    data.utc_timestamp = pd.to_datetime(data.utc_timestamp, utc=True)
    assert data.utc_timestamp.is_unique and data.utc_timestamp.is_monotonic_increasing
    assert (data.utc_timestamp.dt.minute % 15 == 0).all()
    return data


def power(data, site):
    measures = channels(site)
    marker = data["interpolated"].fillna("")
    flagged = np.logical_or.reduce([marker.str.contains(ch, regex=False).to_numpy() for ch in measures])
    numerical = np.isfinite(data[measures]).all(axis=1)
    valid = numerical & ~flagged
    # Each row is a cumulative meter reading at the interval boundary.
    # Both endpoints must be observed. Treat a reset or >80 kW equivalent
    # quarter-hour increase as a discontinuous household meter.
    increment = data[measures].shift(-1) - data[measures]
    contiguous = (data.utc_timestamp.shift(-1) - data.utc_timestamp).eq(pd.Timedelta(minutes=15))
    plausible = increment.ge(-1e-8).all(axis=1) & increment.le(20.).all(axis=1)
    observed_endpoints = valid & valid.shift(-1, fill_value=False) & contiguous
    good = observed_endpoints & plausible
    demand = (increment[measures[0]] - increment[measures[1]]).where(good)
    ts = pd.Series(demand.to_numpy(), index=data.utc_timestamp)
    grouped = ts.resample("30min").agg(["sum", "count"])
    net = grouped["sum"].mul(2.).where(grouped["count"].eq(2))
    return net, int(flagged.sum()), int(good.sum()), int((observed_endpoints & ~plausible).sum())


def evaluate(source):
    data = load(source)
    directory = HERE / "panel"
    directory.mkdir(parents=True, exist_ok=True)
    if source.name != "opsd_select_15min.csv.gz":
        data.to_csv(HERE / "inputs" / "opsd_select_15min.csv.gz", index=False,
                    compression=dict(method="gzip", mtime=0))
    for old in directory.glob("raw_residential*.npz"):
        old.unlink()
    checks = []
    records = []
    provenance = []
    for site in SITES:
        net, flagged, usable, discontinuous = power(data, site)
        history = AnalogHistory(net)
        eligibility = []
        for now in history.origin:
            if history.ready[now-4] and history.slot[now] in TARGET_SLOTS:
                available = len(history.eligible(now))
                eligibility.append((now, available))
        for count in SIZES:
            fit = {}
            for now, amount in eligibility:
                if amount < count:
                    continue
                forecast = history.forecast(now, count)
                if forecast is None:
                    continue
                day = history.local[now].strftime("%Y-%m-%d")
                fit.setdefault(day, []).append((now, forecast))
            dates = sorted(day for day, group in fit.items() if len(group) == 2)
            if len(dates) < 6:
                continue
            dates = [dates[i] for i in np.linspace(0, len(dates) - 1, min(len(dates), 20)).round().astype(int)]
            outputs = {key: [] for key in ("panel", "target", "actual", "origins", "last_read")}
            for day in dates:
                for now, (sample, origin, eligible) in fit[day]:
                    actual = net.iloc[now:now+HORIZON].to_numpy()
                    timestamps = history.local[now:now+HORIZON].tz_localize(None).to_numpy()
                    assert np.isfinite(actual).all()
                    masked = net.copy()
                    masked.iloc[now:] = np.nan
                    fresh = AnalogHistory(masked).forecast(now, count)
                    assert fresh is not None
                    np.testing.assert_array_equal(fresh[0], sample)
                    np.testing.assert_array_equal(fresh[1], origin)
                    output = (sample * POWER_SCALE, timestamps, actual, net.index[now].isoformat(),
                              net.index[origin.max()+HORIZON-1].isoformat())
                    for key, item in zip(outputs, output, strict=True):
                        outputs[key].append(item)
                    _, per_day = np.unique(history.local[origin].strftime("%Y-%m-%d"), return_counts=True)
                    envelope = np.quantile(sample, [.05, .95], axis=0)
                    records.append(dict(
                        site=site, scenarios=count, origin_utc=net.index[now].isoformat(),
                        origin_local=history.local[now].isoformat(),
                        last_sample_end=net.index[origin.max()+HORIZON-1].isoformat(),
                        eligible_distinct=eligible, history_days=len(per_day),
                        day_kish_ess=count**2 / (per_day @ per_day),
                        original_sample_sha256=hash_array(sample),
                        historical_ids_sha256=hash_array(net.index[origin].asi8),
                        measured_reverse_fraction=(actual < 0).mean(),
                        measured_import_fraction=(actual > SOFT_IMPORT).mean(),
                        observed_coverage_90=((actual >= envelope[0]) & (actual <= envelope[1])).mean(),
                    ))
                    checks.append(dict(site=site, scenarios=count, origin_utc=net.index[now].isoformat(),
                                       future_stripped=True, provider_marked_intervals_in_sample=0))
            key = directory / f"raw_{site}_{count}.npz"
            np.savez_compressed(key, **{key: np.array(value) for key, value in outputs.items()})
        provenance.append(dict(site=site, source_url=URL,
                               source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                               source_file=source.name, provider_marked_15min=flagged,
                               available_unflagged_15min=usable, counter_discontinuity_intervals=discontinuous,
                               complete_unflagged_halfhours=net.notna().sum(),
                               min_net_kw=float(net.min()), max_net_kw=float(net.max()),
                               total_halfhours=len(net), record_start=str(net.index[0]),
                               record_end=str(net.index[-1])))
    pd.DataFrame(records).to_csv(directory / "strict_issuance.csv", index=False)
    pd.DataFrame(checks).to_csv(directory / "strict_causality.csv", index=False)
    pd.DataFrame(provenance).to_csv(directory / "strict_provenance.csv", index=False)
    print(pd.DataFrame(records).groupby(["site", "scenarios"]).size().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    evaluate(parser.parse_args().source)


if __name__ == "__main__":
    main()
