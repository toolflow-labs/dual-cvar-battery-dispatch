"""Create a held-out solar-home panel stratified on prior measured export."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "r5/validation"))
import freeze_ausgrid as baseline


CANDIDATES = 80
HOMES = 8
DATES = 10
PRIOR_RELEASE_END = "2012-07-01"


def filter_years(archive, excluded, expected, lower, upper):
    years = []
    for filename in baseline.FILES:
        with archive.open(filename) as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        assert digest == expected[filename.split()[2].replace(".csv", "")]
        frames = []
        with archive.open(filename) as stream:
            for frame in pd.read_csv(stream, skiprows=1, dtype={"Customer": int},
                                     chunksize=4096, keep_default_na=False):
                keep = frame.Customer.between(lower, upper) & ~frame.Customer.isin(excluded)
                if keep.any():
                    frames.append(frame.loc[keep])
        data = pd.concat(frames, ignore_index=True)
        data["Customer"] = data.Customer.astype(str)
        years.append(data)
    return years


def freeze(source, directory, high_export=False):
    if directory.exists() and any(directory.iterdir()):
        raise FileExistsError("Choose a new release directory")
    prior = json.loads(baseline.R4_PROVENANCE.read_text(encoding="utf-8"))
    archive_hash = baseline.hash_file(source)
    assert archive_hash == prior["raw_archive_sha256"]
    excluded = set(map(int, prior["customers"])) | {1, 3}
    lower, upper, number = (81, 160, 6) if high_export else (1, CANDIDATES, HOMES)
    with ZipFile(source) as archive:
        years = filter_years(archive, excluded, prior["raw_csv_hashes"], lower, upper)
    candidates, meters = [], {}
    for customer in sorted(set(range(lower, upper + 1)) - excluded):
        measured = baseline.read_customer(years, customer)
        if measured is None:
            continue
        history = measured.loc[measured.index < PRIOR_RELEASE_END, "net_kw"]
        if not history.lt(0.).any() or not history.gt(baseline.SOFT_IMPORT).any():
            continue
        meters[customer] = measured
        candidates.append(dict(customer=customer, prior_export_slot_fraction=float(history.lt(0).mean()),
                               prior_import_excess_fraction=float(history.gt(baseline.SOFT_IMPORT).mean()),
                               prior_mean_export_kw=float(-history.clip(upper=0.).mean())))
    ranking_key = "prior_mean_export_kw" if high_export else "prior_export_slot_fraction"
    ranking = pd.DataFrame(candidates).sort_values([ranking_key, "customer"])
    assert len(ranking) >= number, (len(ranking), "not enough quality-approved homes")
    if high_export:
        selected = ranking.sort_values([ranking_key, "customer"], ascending=[False, True]).head(number)
    else:
        selected = ranking.iloc[np.linspace(0, len(ranking) - 1, number).round().astype(int)]
    selected_ids = selected.customer.to_list()
    ranking["selected"] = ranking.customer.isin(selected_ids)

    directory.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(directory / "preselection.csv", index=False)
    windows, site_manifests = [], []
    for customer in selected_ids:
        with patch.object(baseline, "DATES", DATES):
            site_manifests.append(baseline.make_panel(directory, customer, meters[customer], windows))
        print(f"Frozen home {customer:03d}", flush=True)
    issue_manifest = directory / "windows.csv"
    pd.DataFrame(windows).to_csv(issue_manifest, index=False)
    provenance = {
        "source_url": baseline.SOURCE_URL,
        "registry_url": baseline.REGISTRY_URL,
        "source_sha256": archive_hash,
        "excluded_r4_aggregate_and_r5_homes": sorted(excluded),
        "selection": (f"Among original IDs {lower}–{upper}, require full two-year actual GC/CL/GG "
                      "and bidirectional training net load. " +
                      ("Take the six highest average observed net export powers of the first provider year. "
                       if high_export else
                       "Take eight evenly ranked homes by measured export-slot fraction of the first provider year. ") +
                      "Dates and issues are uniformly selected from complete dates of the final provider year."),
        "candidate_households": int(len(ranking)),
        "selected_households": selected_ids,
        "dates_per_household": DATES,
        "forecast_audit": "Both nested path ensembles and origin arrays are exactly reconstructed after masking all measurements from the issue onwards.",
        "manifest_sha256": baseline.hash_file(issue_manifest),
        "preselection_sha256": baseline.hash_file(directory / "preselection.csv"),
        "benchmark_parameters": "Archived residential 2 kW / 4 kWh, 50% initial SOC, 1.7 kW import reference, e.g. power/energy model scale 50.",
        "sites": site_manifests,
    }
    (directory / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"{len(ranking)} eligible houses, {len(selected_ids)} frozen, {len(windows)} issue-by-count cases.")


if __name__ == "__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--source", required=True, type=Path)
    options.add_argument("--out", required=True, type=Path)
    options.add_argument("--high-export", action="store_true")
    args = options.parse_args()
    freeze(args.source, args.out, args.high_export)
