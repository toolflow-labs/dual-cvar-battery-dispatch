"""Freeze a month-stratified, outcome-independent Site 2 rolling replay panel."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bold_forecast.causal_transport import HALF_HOUR, ScenarioTransport, clock_slot, seed

DEFAULT_SOURCE = Path("data/legacy_forecast")
HERE = Path(__file__).resolve().parent
SCALE_STEPS = (17, 35)  # 08:30 and 17:30


def eligibility(source, site, old_folders):
    prior = set()
    for file, date_column in (
        ("prior_dates.csv", "date"),
        ("calendar/episodes.csv", "date"),
        ("issued_stress/episodes.csv", "date"),
        ("historical/episodes.csv", "start"),
    ):
        values = pd.to_datetime(pd.read_csv(old_folders / file)[date_column]).dt.normalize()
        prior.update(values)
    prior.update(pd.to_datetime(["2012-12-05", "2013-03-18", "2013-03-19", "2013-03-20",
                                "2013-04-01", "2013-04-15", "2013-05-15", "2013-06-24"]))
    prior = pd.DatetimeIndex(sorted(prior))
    for month in pd.period_range("2012-07", "2013-06", freq="M"):
        selected = []
        for day in pd.date_range(month.start_time, month.end_time.normalize(), freq="D"):
            starts = pd.date_range(day, periods=48, freq="30min")
            if (np.abs((prior - day).days) <= 2).any():
                continue
            if not starts.isin(site.index).all() or not (starts - HALF_HOUR).isin(source.test_origins).all():
                continue
            weekend = day.dayofweek >= 5
            required_weekend = month.month % 2 == 0
            selected.append((weekend != required_weekend, abs(day.day - 23), day))
        if not selected:
            raise ValueError(f"No eligible day in {month}")
        yield min(selected)[2], len(selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=HERE / "panel")
    args = parser.parse_args()
    material = args.source / "pilot_inputs/materials"
    forecast = material / "forecast_release_v1(7)/forecast_release_v1"
    source = ScenarioTransport(forecast, material / "stage5")
    site = pd.read_parquet(forecast / "data/canonical_site2.parquet", columns=["net_kw"]).net_kw
    rows, c4, actual, timestamps, more = [], [], [], [], []
    for day, eligible in eligibility(source, site, args.source / "followup_audit"):
        starts = pd.date_range(day, periods=48, freq="30min")
        ids = source.test_lookup.loc[starts - HALF_HOUR].to_numpy(int)
        rows.append({"date": day.date().isoformat(), "weekday": day.day_name(), "eligible_days": eligible,
                     "outside_old_days": True, "origin_start": starts[0] - HALF_HOUR,
                     "origin_end": starts[-1] - HALF_HOUR})
        c4.append(np.stack([source.scenarios(i)["c4"] for i in ids]))
        timestamps.append(source.times[ids])
        actual.append(site.loc[starts].to_numpy(float))
        np.testing.assert_allclose(actual[-1], source.truth1[ids], rtol=1e-10, atol=1e-7)
        extra = []
        for i in ids[list(SCALE_STEPS)]:
            origin = source.test_origins[i]
            slot = clock_slot(origin)
            pool = source.pools[slot]
            draw = pool[np.random.default_rng(seed(origin, tag=682341)).integers(len(pool), size=100)]
            extra.append(source.points[i] + source.errors[draw] * source.scales[slot])
        more.append(extra)
    args.output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.output / "days.csv", index=False)
    np.savez_compressed(args.output / "site2.npz", c4=np.asarray(c4), c4_extra=np.asarray(more),
                        actual=np.asarray(actual), target=np.asarray(timestamps), extra_step=SCALE_STEPS)
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
