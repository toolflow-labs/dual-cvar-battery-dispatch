#!/usr/bin/env python3
"""Download and rebuild version-pinned public inputs used for the battery experiments."""

from __future__ import annotations

import argparse
import contextlib
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OPSD = "household_data_15min_singleindex.csv"
AUSGRID = "Ausgrid_solar_home_data.zip"
SOURCES = {
    "HomeC-electrical.tar.gz": (
        "https://lass.cs.umass.edu/smarttraces/2017/HomeC-electrical.tar.gz",
        "955e31fa30ba733a850a1262442b13495748b32c9100d31804f90876c0e08783",
    ),
    "HomeF-electrical.tar.gz": (
        "https://lass.cs.umass.edu/smarttraces/2017/HomeF-electrical.tar.gz",
        "e2c214c5c9f02abbb82fffadc22b81dbb838ce1c708a4b761091736e96fb533d",
    ),
    OPSD: (
        "https://data.open-power-system-data.org/household_data/2020-04-15/" + OPSD,
        "eca7dee5ac6e53373cd0209bc05ba3383cd860bfa5d5e995f74fa78db8857c58",
    ),
    AUSGRID: (
        "https://pierreh.eu/downloads/" + AUSGRID,
        "5a766f52b6c8b3b72730380f4422e478934bc94640a4b089dd0e0e3c055c5d82",
    ),
}
UMASS = {
    "C": (1, "use [kW]", (), 347),
    "F": (3, "Usage [kW]", ("2016-07-22", "2016-09-06", "2016-11-11", "2016-11-27"), 343),
}
INPUTS = Path("next_round/reviewer/scenarios/inputs")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(name: str, cache: Path, offline: bool) -> Path:
    url, expected = SOURCES[name]
    target = cache / name
    if target.exists():
        if digest(target) != expected:
            raise ValueError(f"SHA-256 mismatch for {target}. Move the file away and retry.")
        return target
    if offline:
        raise FileNotFoundError(f"Place the original file at {target}\n{url}")
    print(f"Downloading {name} from {url}", flush=True)
    with tempfile.NamedTemporaryFile(dir=cache, prefix=f".{name}-", delete=False) as temp:
        partial = Path(temp.name)
        try:
            with urlopen(Request(url, headers={"User-Agent": "dual-cvar-battery-reproduction/1.0"}), timeout=120) as source:
                shutil.copyfileobj(source, temp)
            temp.flush()
            if digest(partial) != expected:
                raise ValueError(f"SHA-256 mismatch in {url}; expected {expected}.")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return target


def write_gzip(path: Path, frame: pd.DataFrame, **options) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, compression={"method": "gzip", "mtime": 0}, **options)


def rebuild_umass(cache: Path, root: Path, offline: bool) -> None:
    for home, (meter, load, excluded, expected_days) in UMASS.items():
        archive_path = fetch(f"Home{home}-electrical.tar.gz", cache, offline)
        member = f"Home{home}/2016/Home{home}-meter{meter}_2016.csv"
        columns = ("Date & Time", load, "Solar [kW]")
        with tarfile.open(archive_path, "r:gz") as archive:
            with contextlib.closing(archive.extractfile(member)) as stream:
                observations = pd.read_csv(stream, usecols=columns, float_precision="round_trip")
        observations = observations.loc[:, list(columns)]
        observations.columns = ["timestamp", "load_kw", "pv_kw"]
        days = observations.timestamp.str[:10]
        complete = observations.groupby(days).timestamp.transform("size").eq(1440)
        observations = observations.loc[complete & ~days.isin(excluded)]
        if len(observations) != 1440 * expected_days or observations.timestamp.duplicated().any():
            raise ValueError(f"Unexpected number of complete minute observations for Home {home}.")
        destination = root / f"topic_completion/export_transfer/data/umass_{home.lower()}.csv.gz"
        write_gzip(destination, observations, float_format="%.9g")
        print(f"Home {home}: {expected_days} complete days -> {destination}", flush=True)


def opsd_columns(*sites: int) -> list[str]:
    channels = [f"DE_KN_residential{site}_{key}" for site in sites
                for key in ("grid_import", "grid_export", "pv")]
    return ["utc_timestamp", "interpolated", *channels]


def rebuild_cossmic(cache: Path, root: Path, offline: bool) -> None:
    source = fetch(OPSD, cache, offline)
    fields = opsd_columns(3, 6)
    with np.errstate(invalid="ignore"):
        observed = pd.read_csv(source, usecols=fields).loc[:, fields]
        observed["utc_timestamp"] = pd.to_datetime(observed.utc_timestamp, utc=True)
        write_gzip(root / INPUTS / "opsd_select_15min.csv.gz", observed)
        fields = opsd_columns(4)
        observed = pd.read_csv(source, usecols=fields, float_precision="round_trip").loc[:, fields]
        write_gzip(root / "r5/validation/fixtures/opsd_2020-04-15_residential4_15min.csv.gz", observed)
    print(f"CoSSMic: rebuilt the required public columns from {source}", flush=True)


def read_ausgrid_year(archive: ZipFile, name: str, provenance: dict) -> pd.DataFrame:
    with archive.open(name) as stream:
        actual_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    year = Path(name).stem.split()[-1]
    if actual_digest != provenance["raw_csv_hashes"][year]:
        raise ValueError(f"Unexpected CSV hash for {name}.")
    with archive.open(name) as stream:
        data = pd.read_csv(stream, skiprows=1, low_memory=False, keep_default_na=False)
    data = data.loc[data.Customer.isin(provenance["customers"])].copy()
    date_format = "%d-%b-%y" if year == "2010-2011" else "%d/%m/%Y"
    data["date"] = pd.to_datetime(data.date, format=date_format)
    quality = (
        data["Row Quality"].str.strip().ne("").groupby(data.date).any()
        if "Row Quality" in data
        else pd.Series(False, index=pd.DatetimeIndex(data.date.unique()).sort_values())
    )
    period_columns = list(data.columns[5:53])
    if period_columns[0] != "0:30" or period_columns[-1] != "0:00":
        raise ValueError(f"Unexpected half-hour column ordering in {name}.")
    data[period_columns] = data[period_columns].astype(float)
    totals = data.groupby(["Consumption Category", "date"])[period_columns].sum()
    days = totals.loc["GC"].index
    if not days.equals(pd.date_range(days[0], periods=len(days), freq="D")):
        raise ValueError(f"Unexpected dates for Ausgrid import records in {name}.")
    if any(not totals.loc[channel].index.equals(days) for channel in ("CL", "GG")):
        raise ValueError(f"Meter channels do not cover identical dates in {name}.")
    return pd.DataFrame({
        "timestamp": pd.date_range(days[0], periods=len(days) * 48, freq="30min"),
        "gc_kw": 2.0 * totals.loc["GC"].to_numpy().ravel(),
        "cl_kw": 2.0 * totals.loc["CL"].to_numpy().ravel(),
        "pv_kw": 2.0 * totals.loc["GG"].to_numpy().ravel(),
        "include_quality_sensitivity": np.repeat(~quality.reindex(days).to_numpy(), 48).astype(int),
    })


def rebuild_ausgrid(cache: Path, root: Path, offline: bool) -> None:
    source = fetch(AUSGRID, cache, offline)
    provenance = json.loads((root / INPUTS / "ausgrid_provenance.json").read_text(encoding="utf-8"))
    with ZipFile(source) as archive:
        frames = [
            read_ausgrid_year(archive, f"Solar home {year}.csv", provenance)
            for year in ("2010-2011", "2011-2012", "2012-2013")
        ]
    data = pd.concat(frames, ignore_index=True)
    data["load_kw"] = data.gc_kw + data.cl_kw
    data["net_kw"] = data.load_kw - data.pv_kw
    data["split"] = np.select(
        [data.timestamp.lt("2012-04-01"), data.timestamp.lt("2012-07-01")],
        ["Train", "Calibration"], default="Final Test",
    )
    columns = ["timestamp", "gc_kw", "cl_kw", "pv_kw", "load_kw", "net_kw", "split",
               "include_quality_sensitivity"]
    csv = data.loc[:, columns].to_csv(index=False, float_format="%.9f").encode()
    if hashlib.sha256(csv).hexdigest() != provenance["csv_sha256"]:
        raise ValueError("Rebuilt Ausgrid aggregate does not match the study's frozen CSV hash.")
    path = root / INPUTS / "ausgrid_site2.csv.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(csv, mtime=0))
    print(f"Ausgrid: rebuilt {len(data)} aggregate half-hours and retained {source}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", choices=("all", "umass", "cossmic", "ausgrid"), default="all")
    parser.add_argument("--data-dir", type=Path, help="Cache holding the original provider artifacts.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Project root for generated benchmark inputs.")
    parser.add_argument("--offline", action="store_true", help="Require already downloaded and byte-identical artifacts.")
    args = parser.parse_args()
    cache = (args.data_dir or args.root / "data/public_raw").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    rebuilders = {"umass": rebuild_umass, "cossmic": rebuild_cossmic, "ausgrid": rebuild_ausgrid}
    try:
        for name, rebuild in rebuilders.items():
            if args.dataset in ("all", name):
                rebuild(cache, args.root.resolve(), args.offline)
    except (OSError, URLError, ValueError) as exc:
        parser.exit(1, f"{exc}\nSee DATA.md for direct downloads and offline placement.\n")


if __name__ == "__main__":
    main()
