#!/usr/bin/env python3
"""Freeze direct, previously untested Ausgrid household meter cases."""

from __future__ import annotations

import argparse
import csv
from hashlib import sha256
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from freeze_external import (
    COUNTS, DATES, HORIZON, LOOKBACK, POWER_SCALE, ROOT, SOFT_IMPORT, TARGET_SLOTS,
    AnalogHistory, hash_array, hash_file,
)


SOURCE_URL = "https://pierreh.eu/downloads/Ausgrid_solar_home_data.zip"
REGISTRY_URL = "https://ieee-pes-data-sharing.org/datasets/detail/5795a399-f06e-4747-b518-cb9d961616a2"
R4_PROVENANCE = ROOT / "next_round/reviewer/scenarios/inputs/ausgrid_provenance.json"
FILES = ("Solar home 2011-2012.csv", "Solar home 2012-2013.csv")
YEARS = (366, 365)
CATEGORIES = ("GC", "CL", "GG")


def read_extracted_days(archive, excluded):
    result, hashes = [], {}
    for name in FILES:
        with archive.open(name) as stream:
            hashes[name] = sha256(stream.read()).hexdigest()
        with archive.open(name) as stream:
            records = csv.reader(TextIOWrapper(stream, encoding="utf-8-sig"))
            next(records)
            header = next(records)
            assert header[:5] == ["Customer", "Generator Capacity", "Postcode", "Consumption Category", "date"]
            assert header[5] == "0:30" and header[52:] == ["0:00", "Row Quality"]
            # The first two eligible IDs were precommitted. Only the first 20
            # IDs need be considered provided both are found within them.
            result.append(pd.DataFrame(
                [row for row in records if int(row[0]) <= 20 and int(row[0]) not in excluded],
                columns=header,
            ))
    return result, hashes


def read_customer(groups, customer):
    frames = []
    for group, days in zip(groups, YEARS, strict=True):
        raw = group.loc[group.Customer.eq(str(customer))]
        if len(raw) != days * len(CATEGORIES) or raw["Row Quality"].str.strip().ne("").any():
            return None
        days_by_category = {}
        for category in CATEGORIES:
            meter = raw.loc[raw["Consumption Category"].eq(category)].copy()
            meter["date"] = pd.to_datetime(meter["date"], dayfirst=True, format="%d/%m/%Y")
            meter = meter.sort_values("date")
            if len(meter) != days or meter["date"].duplicated().any():
                return None
            dates = pd.DatetimeIndex(meter["date"])
            if not dates.equals(pd.date_range(dates[0], periods=days, freq="D")):
                return None
            power = 2 * meter.iloc[:, 5:53].astype(float).to_numpy().ravel()
            assert np.isfinite(power).all() and (power >= 0).all()
            days_by_category[category] = pd.Series(power, index=pd.date_range(dates[0], periods=len(power), freq="30min"))
        frame = pd.DataFrame(days_by_category)
        assert len(frame.dropna()) == days * HORIZON
        frames.append(frame)
    all_years = pd.concat(frames).rename(columns={"GC": "gc_kw", "CL": "cl_kw", "GG": "pv_kw"})
    assert all_years.index.equals(pd.date_range("2011-07-01", periods=sum(YEARS) * HORIZON, freq="30min"))
    all_years["net_kw"] = all_years.gc_kw + all_years.cl_kw - all_years.pv_kw
    return all_years


def make_panel(out, customer, meters, ledger):
    site = f"residential_au_{customer:03d}"
    net = meters.net_kw
    history = AnalogHistory(net, timezone=None)
    eligible = {}
    start = int(net.index.get_loc(pd.Timestamp("2012-07-01")))
    for issue in history.origin:
        issue = int(issue)
        if issue < start or history.slot[issue] not in TARGET_SLOTS:
            continue
        if not history.ready[issue - LOOKBACK] or len(history.eligible(issue)) < COUNTS[-1]:
            continue
        top = history.forecast(issue, COUNTS[-1])
        if top is None:
            continue
        date = history.local[issue].strftime("%Y-%m-%d")
        eligible.setdefault(date, []).append((issue, top))
    dates = [date for date in sorted(eligible)
             if sorted(history.slot[i] for i, _ in eligible[date]) == list(TARGET_SLOTS)]
    assert len(dates) >= DATES
    chosen = [dates[i] for i in np.linspace(0, len(dates) - 1, DATES).round().astype(int)]
    issues = [entry for date in chosen for entry in eligible[date]]
    payload = {n: {"panel": [], "target": [], "actual": [], "origins": [], "limit": [],
                   "last_read": [], "source_path_starts_ns": []} for n in COUNTS}
    for issue, (top, top_indices, availability) in issues:
        truncated = net.copy()
        truncated.iloc[issue:] = np.nan
        verified = AnalogHistory(truncated, timezone=None)
        timestamps = net.index[issue:issue + HORIZON].to_numpy()
        origin = str(net.index[issue])
        actual = net.iloc[issue:issue + HORIZON].to_numpy()
        for count in COUNTS:
            values, indices, _ = verified.forecast(issue, count)
            assert np.array_equal(values, top[:count]) and np.array_equal(indices, top_indices[:count])
            assert int(indices.max()) + HORIZON <= issue
            assert np.unique(values, axis=0).shape == values.shape
            endpoint = str(net.index[int(indices.max()) + HORIZON])
            path_times = net.index[indices].asi8
            scaled = values * POWER_SCALE
            entries = (scaled, timestamps, actual, origin, SOFT_IMPORT * POWER_SCALE, endpoint, path_times)
            for array, entry in zip(payload[count].values(), entries, strict=True):
                array.append(entry)
            ledger.append(dict(sample=f"ausgrid_house_{customer:03d}_{count}", panel="fresh_ausgrid_house",
                               site=site, origin=origin, paths=count, horizon=HORIZON,
                               import_reference=SOFT_IMPORT * POWER_SCALE, path_digest=hash_array(scaled),
                               time_digest=hash_array(np.asarray(timestamps, dtype="datetime64[ns]")),
                               source_path_digest=hash_array(path_times), latest_path_boundary_local=endpoint,
                               eligible_distinct=availability, scenario_export_step_fraction=np.mean(values < 0),
                               scenario_above_import_step_fraction=np.mean(values > SOFT_IMPORT),
                               future_removed_exact_match=True))
    hashes = {}
    for n, values in payload.items():
        file = out / f"{site}_{n}.npz"
        np.savez_compressed(file, **{name: np.asarray(items) for name, items in values.items()})
        hashes[file.name] = hash_file(file)
    subset = out / f"{site}_measured.csv.gz"
    meters.rename_axis("timestamp_local_standard").to_csv(subset, compression={"method": "gzip", "mtime": 0})
    hashes[subset.name] = hash_file(subset)
    return dict(site=site, total_dates_with_slots=len(dates), selected_dates=chosen,
                windows_each_at_400_and_800=len(issues), output_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    if out.is_dir() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty fixture directory: {out}")
    prior = json.loads(R4_PROVENANCE.read_text(encoding="utf-8"))
    source_digest = hash_file(args.source)
    assert source_digest == prior["raw_archive_sha256"]
    with ZipFile(args.source) as archive:
        years, source_hashes = read_extracted_days(archive, prior["customers"])
    for name, digest in source_hashes.items():
        assert digest == prior["raw_csv_hashes"][name.split()[2].replace(".csv", "")]

    chosen = {}
    for customer in range(1, 21):
        if customer in prior["customers"]:
            continue
        data = read_customer(years, customer)
        if data is not None and data.net_kw.lt(0).any() and data.net_kw.gt(SOFT_IMPORT).any():
            chosen[customer] = data
        if len(chosen) == 2:
            break
    assert len(chosen) == 2
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    provenance = dict(
        dataset="Ausgrid Solar Home Electricity Data", publisher="Ausgrid", source_url=SOURCE_URL,
        registry_url=REGISTRY_URL, source_sha256=source_digest,
        raw_csv_hashes=source_hashes, disjoint_from_all_50_r4_aggregate_customer_ids=True,
        id_selector="The two lowest IDs outside the former aggregate with complete actual GC, CL and GG every day in tagged years, with export and high-import records.",
        interval_clock="Provider local clock labels carried as naive 48-period daily series; half-hour ending labels translated to interval starts. No timezone conversion.",
        issuance="Both standard issue slots with 800 distinct prior paths; 20 dates evenly distributed over the final year.",
        no_solver_outcomes_used=True, physically_actual_meter_rows_only=True,
        independently_rebuilt_with_future_removed=True,
        households=[make_panel(out, customer, data, rows) for customer, data in chosen.items()],
    )
    manifest = out / "ausgrid_households_windows.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    provenance["manifest_sha256"] = hash_file(manifest)
    (out / "ausgrid_households_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
