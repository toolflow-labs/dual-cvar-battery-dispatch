#!/usr/bin/env python3
"""Freeze the extra CoSSMic R5 household before solving any benchmark."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "next_round/reviewer/scenarios"))
from panel import AnalogHistory, HORIZON, LOOKBACK, POWER_SCALE, SOFT_IMPORT, TARGET_SLOTS
from strict_cossmic import channels, power


HOUSE = "residential4"
COUNTS = (400, 800)
DATES = 20
SOURCE_URL = ("https://data.open-power-system-data.org/household_data/2020-04-15/"
              "household_data_15min_singleindex.csv")


def hash_file(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def hash_array(values):
    return sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def freeze(source: Path, out: Path, *, official: bool):
    if out.is_dir() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty fixture directory: {out}")
    fields = ["utc_timestamp", "interpolated", *channels(HOUSE)]
    observed = pd.read_csv(source, usecols=fields, float_precision="round_trip")[fields]
    out.mkdir(parents=True, exist_ok=True)
    source_copy = out / "opsd_2020-04-15_residential4_15min.csv.gz"
    observed.to_csv(source_copy, index=False, compression={"method": "gzip", "mtime": 0})
    reread = pd.read_csv(source_copy, float_precision="round_trip")
    pd.testing.assert_frame_equal(observed, reread, check_exact=True)
    observed.utc_timestamp = pd.to_datetime(observed.utc_timestamp, utc=True)
    assert observed.utc_timestamp.is_unique and observed.utc_timestamp.is_monotonic_increasing
    assert (observed.utc_timestamp.dt.minute % 15 == 0).all()

    net, marked, usable, discontinuities = power(observed, HOUSE)
    history = AnalogHistory(net)
    available = {}
    for issue in history.origin:
        issue = int(issue)
        if not history.ready[issue - LOOKBACK] or history.slot[issue] not in TARGET_SLOTS:
            continue
        if len(history.eligible(issue)) < COUNTS[-1]:
            continue
        top = history.forecast(issue, COUNTS[-1])
        if top is None:
            continue
        date = history.local[issue].strftime("%Y-%m-%d")
        available.setdefault(date, []).append((issue, top))

    dates = [date for date in sorted(available)
             if sorted(history.slot[i] for i, _ in available[date]) == list(TARGET_SLOTS)]
    if len(dates) < DATES:
        raise ValueError(f"Only {len(dates)} eligible dates with both slots")
    chosen = [dates[i] for i in np.linspace(0, len(dates) - 1, DATES).round().astype(int)]
    issues = [entry for date in chosen for entry in available[date]]

    ledger = []
    payload = {n: {"panel": [], "target": [], "actual": [], "origins": [], "limit": [],
                   "last_read": [], "source_path_starts_utc_ns": []} for n in COUNTS}
    for issue, (top, top_indices, eligible_paths) in issues:
        masked = net.copy()
        masked.iloc[issue:] = np.nan
        masked_history = AnalogHistory(masked)
        verified = history.forecast(issue, COUNTS[0])
        assert verified is not None and np.array_equal(top[:COUNTS[0]], verified[0])
        assert np.array_equal(top_indices[:COUNTS[0]], verified[1])
        timestamps = history.local[issue:issue + HORIZON].tz_localize(None).to_numpy()
        actual = net.iloc[issue:issue + HORIZON].to_numpy(copy=True)
        assert np.isfinite(actual).all() and np.isfinite(top).all()
        origin = net.index[issue].isoformat()
        for n in COUNTS:
            sample, previous = top[:n], top_indices[:n]
            causal = masked_history.forecast(issue, n)
            assert causal is not None and np.array_equal(sample, causal[0])
            assert np.array_equal(previous, causal[1])
            assert int(previous.max()) + HORIZON <= issue
            assert np.unique(sample, axis=0).shape == sample.shape
            interval_end = net.index[int(previous.max()) + HORIZON].isoformat()
            path_starts = net.index[previous].asi8
            scenario_scale = sample * POWER_SCALE
            active_dates = history.local[previous].strftime("%Y-%m-%d")
            _, multiplicities = np.unique(active_dates, return_counts=True)
            values = (scenario_scale, timestamps, actual, origin, SOFT_IMPORT * POWER_SCALE,
                      interval_end, path_starts)
            for arrays, value in zip(payload[n].values(), values, strict=True):
                arrays.append(value)
            ledger.append(dict(
                sample=f"cossmic4_r5_{n}", panel="fresh_cossmic4", site="raw_residential4",
                origin=origin, origin_local=history.local[issue].isoformat(), paths=n,
                horizon=HORIZON, import_reference=SOFT_IMPORT * POWER_SCALE,
                path_digest=hash_array(scenario_scale),
                time_digest=hash_array(np.asarray(timestamps, dtype="datetime64[ns]")),
                source_path_digest=hash_array(path_starts),
                latest_path_boundary_utc=interval_end, eligible_distinct=eligible_paths,
                dates_in_paths=len(multiplicities), source_day_kish_ess=n**2 / (multiplicities @ multiplicities),
                scenario_export_step_fraction=np.mean(sample < 0),
                scenario_above_import_step_fraction=np.mean(sample > SOFT_IMPORT),
                future_removed_exact_match=True,
            ))

    file_hash = {}
    for n, arrays in payload.items():
        path = out / f"raw_residential4_{n}.npz"
        np.savez_compressed(path, **{name: np.asarray(values) for name, values in arrays.items()})
        file_hash[path.name] = hash_file(path)
    manifest = out / "cossmic4_windows.csv"
    pd.DataFrame(ledger).to_csv(manifest, index=False)
    checks = {
        "source_url": SOURCE_URL,
        "official_csv_sha256": hash_file(source) if official else None,
        "archived_subset_sha256": hash_file(source_copy),
        "house": HOUSE,
        "provider_marked_15min": marked,
        "unflagged_contiguous_plausible_15min": usable,
        "unflagged_counter_discontinuities": discontinuities,
        "complete_observed_halfhours": int(net.notna().sum()),
        "utc_coverage": [str(net.index[0]), str(net.index[-1])],
        "eligible_dates_with_both_slots": len(dates),
        "chosen_local_dates": chosen,
        "windows_each_at_400_and_800": len(issues),
        "manifest_sha256": hash_file(manifest),
        "fixture_sha256": file_hash,
        "prior_use": "Outside the R4 dual-CVaR algorithm design and tuning; the home is in earlier unrelated studies.",
        "selection": "Twenty evenly spaced dates with both observed slots and 800 prior distinct paths; no solver outcomes.",
        "forecast_causality": "All 80 forecasts and origin lists exactly reproduced after masking data at and beyond issue.",
        "physical_setup": "R4 household settings: scale 50, 0.5 h, 48 steps, 2 kW/4 kWh, 1.70 kW import reference.",
    }
    (out / "cossmic4_provenance.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archived-column-subset", action="store_true")
    args = parser.parse_args()
    freeze(args.source, args.out, official=not args.archived_column_subset)


if __name__ == "__main__":
    main()
