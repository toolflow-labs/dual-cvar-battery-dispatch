#!/usr/bin/env python3
"""Rebuild the two R6 Ausgrid panels from archived measured meter series."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rebuild(root, output, compare_original=False):
    sys.path.insert(0, str(root / "r5/validation"))
    from freeze_ausgrid import (AnalogHistory, COUNTS, HORIZON, POWER_SCALE,
                                SOFT_IMPORT, hash_array, hash_file)

    counts = {}
    for panel in ("fixtures", "high_export_fixtures"):
        archive = root / "r6/households" / panel
        destination = output / panel
        destination.mkdir(parents=True, exist_ok=True)
        provenance = json.loads((archive / "provenance.json").read_text(encoding="utf-8"))
        for name, digest_key in (("windows.csv", "manifest_sha256"),
                                 ("preselection.csv", "preselection_sha256")):
            require(hash_file(archive / name) == provenance[digest_key],
                    f"Unexpected fingerprint for {archive / name}")
            shutil.copyfile(archive / name, destination / name)
        shutil.copyfile(archive / "provenance.json", destination / "provenance.json")
        windows = pd.read_csv(archive / "windows.csv")
        panel_counts = {"homes": len(provenance["sites"]), "issue_path_pairs": 0,
                        "arrays": 0, "byte_identical_npz": 0}
        for metadata in provenance["sites"]:
            site = metadata["site"]
            measured = archive / f"{site}_measured.csv.gz"
            require(hash_file(measured) == metadata["output_sha256"][measured.name],
                    f"Unexpected fingerprint for {measured}")
            net = pd.read_csv(measured, parse_dates=["timestamp_local_standard"],
                              float_precision="round_trip").set_index("timestamp_local_standard").net_kw
            time_index = pd.date_range("2011-07-01", "2013-06-30 23:30", freq="30min")
            require(net.index.equals(time_index) and np.isfinite(net).all(),
                    f"Incomplete measured meter series for {site}")
            windows_for_site = windows[windows.site.eq(site)]
            origins = windows_for_site.origin.drop_duplicates()
            require(len(origins) == metadata["windows_each_at_400_and_800"],
                    f"Unexpected number of forecast issues for {site}")
            inputs = {
                count: {name: [] for name in ("panel", "target", "actual", "origins", "limit",
                                             "last_read", "source_path_starts_ns")}
                for count in COUNTS
            }
            for origin in origins:
                issue = int(net.index.get_loc(pd.Timestamp(origin)))
                masked = net.copy()
                masked.iloc[issue:] = np.nan
                history = AnalogHistory(masked, timezone=None)
                timestamps = net.index[issue:issue + HORIZON].to_numpy()
                actual = net.iloc[issue:issue + HORIZON].to_numpy()
                path_rows = windows_for_site[windows_for_site.origin.eq(origin)].set_index("paths")
                require(tuple(path_rows.index) == COUNTS,
                        f"Missing or reordered nested scenario counts at {site}, {origin}")
                trajectories = []
                for count, row in path_rows.iterrows():
                    forecast = history.forecast(issue, count)
                    label = f"{site}, {origin}, {count} paths"
                    require(forecast is not None, f"Forecast unavailable for {label}")
                    values, indices, availability = forecast
                    latest = int(indices.max()) + HORIZON
                    require(latest <= issue, f"Future readings selected for {label}")
                    endpoint = str(net.index[latest])
                    times = net.index[indices].asi8
                    scaled = values * POWER_SCALE
                    require(row.future_removed_exact_match and
                            row.eligible_distinct == availability and
                            row.horizon == HORIZON and
                            row.import_reference == SOFT_IMPORT * POWER_SCALE and
                            endpoint == row.latest_path_boundary_local and
                            hash_array(times) == row.source_path_digest and
                            hash_array(scaled) == row.path_digest and
                            hash_array(np.asarray(timestamps, dtype="datetime64[ns]")) == row.time_digest,
                            f"Fingerprint or metadata mismatch for {label}")
                    trajectories.append((values, indices))
                    entries = scaled, timestamps, actual, origin, row.import_reference, endpoint, times
                    for values_at_origins, entry in zip(inputs[count].values(), entries, strict=True):
                        values_at_origins.append(entry)
                for smaller, larger in zip(trajectories[0], trajectories[1], strict=True):
                    require(np.array_equal(smaller, larger[:COUNTS[0]]),
                            f"Nonnested scenario inputs at {site}, {origin}")
            for count, arrays in inputs.items():
                target = destination / f"{site}_{count}.npz"
                payload = {name: np.asarray(values) for name, values in arrays.items()}
                np.savez_compressed(target, **payload)
                if hash_file(target) == metadata["output_sha256"][target.name]:
                    panel_counts["byte_identical_npz"] += 1
                if compare_original:
                    with np.load(archive / target.name) as original:
                        require(set(original.files) == set(payload), f"Field mismatch in {target.name}")
                        for key, array in payload.items():
                            require(original[key].dtype == array.dtype and np.array_equal(original[key], array),
                                    f"Mismatch in array {key} of {target.name}")
                panel_counts["arrays"] += 1
            panel_counts["issue_path_pairs"] += len(windows_for_site)
        require(panel_counts["issue_path_pairs"] == len(windows), f"Unprocessed issues in {panel}")
        counts[panel] = panel_counts
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compare-original", action="store_true",
                        help="also require exact dtype and element agreement with development NPZs")
    args = parser.parse_args()
    counts = rebuild(args.archive_root.resolve(), args.out, args.compare_original)
    report = json.dumps(counts, indent=2) + "\n"
    (args.out / "rebuild_report.json").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
