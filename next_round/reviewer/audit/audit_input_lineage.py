"""Data-content and chronology checks, without running any solver."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


def cossmic():
    directory = ROOT / "next_round/reviewer/scenarios/panel"
    summaries = pd.read_csv(directory / "provenance.csv").set_index("site")
    ledger = pd.read_csv(directory / "issuance.csv")
    for site, meta in summaries.iterrows():
        path = ROOT / meta.path
        assert checksum(path) == meta.sha256
        raw = pd.read_csv(path, parse_dates=["utc_timestamp"]).set_index("utc_timestamp")
        assert raw.index.is_unique and raw.index.is_monotonic_increasing
        assert np.all(raw.index.second == 0) and np.isfinite(raw).all().all()
        bins = raw.resample("30min")
        values = bins.sum(min_count=30).mul(2)
        series = values.load_kwh - values.pv_kwh
        local = series.index.tz_convert("Europe/Berlin")
        slots = np.asarray(local.hour * 2 + local.minute // 30)
        weekends = np.asarray(local.dayofweek >= 5)
        data = series.to_numpy()
        complete = np.r_[0, np.cumsum(np.isfinite(data))]
        possibilities = np.arange(4, len(data) - 47)
        valid = complete[possibilities + 48] - complete[possibilities - 4] == 52
        possibilities = possibilities[valid]
        assert series.notna().sum() == meta.observed_halfhours
        assert ((series < 0).sum(), (series > 1.7).sum()) == (
            meta.negative_halfhours, meta.above_reference_import
        )
        for samples in sorted(ledger.loc[ledger.site == site, "scenarios"].unique()):
            local_ledger = ledger[(ledger.site == site) & (ledger.scenarios == samples)].reset_index(drop=True)
            with np.load(directory / f"{site}_{samples}.npz", allow_pickle=False) as stored:
                x, target, actual = stored["panel"], stored["target"], stored["actual"]
                assert len(x) == len(local_ledger)
                for row in local_ledger.itertuples():
                    now = series.index.get_loc(row.origin_utc)
                    allowed = (possibilities <= now - 48)
                    allowed &= np.abs(slots[possibilities] - slots[now]) <= 2
                    starts = possibilities[allowed]
                    observed = data[now - 4:now]
                    fingerprints = data[starts[:, None] + np.arange(-4, 0)]
                    weight = np.array([.15, .20, .25, .40])
                    divisor = max(.2, float(np.quantile(np.abs(fingerprints), .75)))
                    distances = (np.abs(fingerprints - observed) @ weight) / divisor
                    distances += .07 * (weekends[starts] != weekends[now])
                    ordered = starts[np.argsort(distances, kind="stable")]
                    matched = []
                    seen = set()
                    for begin in ordered:
                        fingerprint = data[begin:begin + 48].tobytes()
                        if fingerprint not in seen:
                            seen.add(fingerprint)
                            matched.append(begin)
                            if len(matched) == samples:
                                break
                    matched = np.array(matched)
                    regenerated = data[matched[:, None] + np.arange(48)]
                    np.testing.assert_array_equal(regenerated * 50., x[row.Index])
                    np.testing.assert_array_equal(data[now:now + 48], actual[row.Index])
                    np.testing.assert_array_equal(
                        local[now:now + 48].tz_localize(None).to_numpy(), target[row.Index]
                    )
                    assert str(series.index[matched.max() + 47]) == row.latest_path_end_utc
                    assert array_hash(series.index[matched].asi8) == row.historical_path_sha256
                    assert array_hash(regenerated) == row.scenario_matrix_sha256
                    assert matched.max() + 48 <= now
            yield dict(dataset="CoSSMic processed traces", site=site, sample=samples,
                       observed_issues=len(local_ledger), observed_periods=meta.observed_halfhours,
                       source_sha256=meta.sha256,
                       scope="Independent causal reconstruction of every path on frozen input")


def umass():
    for site in ("c", "f"):
        source = ROOT / f"topic_completion/export_transfer/data/umass_{site}.csv.gz"
        series = pd.read_csv(source, parse_dates=["timestamp"]).set_index("timestamp")
        assert series.index.is_unique and series.index.is_monotonic_increasing
        assert np.all(series.index.second == 0) and np.isfinite(series).all().all()
        assert (series[["load_kw", "pv_kw"]] >= 0).all().all()
        bins = (series.load_kw - series.pv_kw).resample("30min")
        half_hour = bins.mean().where(bins.count() == 30)
        scope = ROOT / f"qualify_round/bess_external/umass_{site}"
        ledger = pd.read_csv(scope.with_name(scope.name + "_issuance.csv"))
        for field in ("origin", "last_history_read", "observed_last_input"):
            ledger[field] = pd.to_datetime(ledger[field])
        assert (ledger.last_history_read < ledger.origin).all()
        assert (ledger.observed_last_input == ledger.origin - pd.Timedelta(minutes=30)).all()
        with np.load(scope.with_suffix(".npz"), allow_pickle=False) as release:
            scenarios, targets, actual = release["c4"], release["target"], release["actual"]
            assert scenarios.shape == (12, 48, 100, 48)
            assert np.isfinite(scenarios).all()
            np.testing.assert_array_equal(targets[:, :, 0].ravel(), ledger.origin.to_numpy())
            actual_from_source = half_hour.reindex(ledger.origin).to_numpy().reshape(12, 48)
            np.testing.assert_allclose(actual_from_source * 50., actual, rtol=3e-13, atol=1e-12)
        yield dict(dataset="UMass Smart* normalized traces", site=site, sample=100,
                   observed_issues=len(ledger), observed_periods=int(half_hour.notna().sum()),
                   source_sha256=checksum(source),
                   scope="Check timestamps, data origin ledger and realized first intervals in archive")


def umass_fresh_opportunity():
    table = pd.read_csv(ROOT / "next_round/integration/closest.csv")
    included = table.loc[table["sample"].eq("fresh_800"), ["site", "origin"]].drop_duplicates()
    excluded = pd.read_csv(ROOT / "next_round/integration/closest_excluded.csv")
    records = []
    for site in ("c", "f"):
        source = ROOT / f"topic_completion/export_transfer/data/umass_{site}.csv.gz"
        raw = pd.read_csv(source, parse_dates=["timestamp"]).set_index("timestamp")
        period = (raw.load_kw - raw.pv_kw).resample("30min")
        measure = period.mean().where(period.count() == 30)
        include = included.loc[included.site.eq(site), "origin"].tolist()
        omit = [pd.Timestamp(row.date) + pd.Timedelta(minutes=30 * row.slot)
                for row in excluded[excluded.site.eq(site)].itertuples()]
        for origin in [*include, *omit]:
            now = measure.index.get_loc(pd.Timestamp(origin))
            observed_past = measure.iloc[now - 4:now].notna().sum()
            actual = measure.iloc[now:now + 48]
            if origin in include:
                assert len(actual) == 48 and actual.notna().all() and observed_past == 4
            else:
                assert observed_past == 0
            records.append(dict(site=site, origin=origin, included=origin in include,
                                observed_lookback=int(observed_past),
                                observed_outcome_periods=int(actual.notna().sum()),
                                realized_export_periods=int((actual < 0).sum()),
                                realized_import_over_1_7_kw_periods=int((actual > 1.7).sum())))
    return pd.DataFrame(records)


def ausgrid():
    directory = ROOT / "sci_ready/fast_scheduling/panel"
    dates = pd.read_csv(directory / "days.csv")
    with np.load(directory / "site2.npz", allow_pickle=False) as source:
        scenario, actual, target = source["c4"], source["actual"], source["target"]
        assert scenario.shape == (12, 48, 100, 48) and actual.shape == (12, 48)
        assert np.isfinite(scenario).all() and np.isfinite(actual).all()
        assert np.all(np.diff(target, axis=-1) == np.timedelta64(30, "m"))
        assert np.all(np.diff(target[:, :, 0], axis=-1) == np.timedelta64(30, "m"))
        np.testing.assert_array_equal(
            pd.DatetimeIndex(target[:, 0, 0]).strftime("%Y-%m-%d"), dates.date.to_numpy()
        )
    yield dict(dataset="Ausgrid-derived archived site 2 forecasts", site="site2", sample=100,
               observed_issues=len(dates)*48, observed_periods=actual.size,
               source_sha256=checksum(directory / "site2.npz"),
               scope="Archived forecast shape and calendar integrity, no upstream source reconstruction")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "input_lineage_audit.csv")
    args = parser.parse_args()
    results = pd.DataFrame([*cossmic(), *umass(), *ausgrid()])
    results.to_csv(args.out, index=False)
    path = args.out.with_name("umass_fresh_opportunity.csv")
    umass_fresh_opportunity().to_csv(path, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
