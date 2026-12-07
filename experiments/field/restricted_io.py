"""Input validation and restricted paths shared by the optional field runs."""

import os
from pathlib import Path
import re

import numpy as np
import pandas as pd

ZONE = "Asia/Shanghai"
ROOT = Path(__file__).resolve().parents[2]


def private_path(value):
    """Prevent accidental staging of private meter inputs or results."""
    path = Path(value).expanduser().resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Place field inputs and outputs outside the repository checkout")
    os.umask(0o077)
    return path


def read_series(path, interval="30min"):
    """Read local timestamp and verified net active power, preserving gaps."""
    frame = pd.read_csv(private_path(path), usecols=["timestamp", "net_kw"])
    if frame.empty:
        raise ValueError("The field power file contains no readings")
    index = pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], format="ISO8601"))
    if index.tz is not None:
        raise ValueError("Use local timestamps without timezone offsets")
    if (index.hasnans or not index.is_monotonic_increasing or not index.is_unique
            or not index.equals(index.floor(interval))):
        raise ValueError(f"Expected unique, ordered timestamps on {interval} boundaries")
    values = pd.to_numeric(frame["net_kw"], errors="raise").to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError("Net active power must be finite or missing")
    return pd.Series(values, index=index.tz_localize(ZONE)).asfreq(interval)


def month_start(value):
    if not re.fullmatch(r"\d{4}-(?:0[1-9]|1[0-2])", value):
        raise ValueError("Supply months in YYYY-MM format")
    return pd.Timestamp(f"{value}-01", tz=ZONE)


def holdout_months(net, start=None, stop=None):
    first = net.index[0]
    last = net.index[-1]
    start = first.normalize() + pd.offsets.MonthBegin() if start is None else month_start(start)
    stop = last.normalize() + pd.offsets.MonthBegin() if stop is None else month_start(stop)
    if start <= first or start > last or stop <= start or stop > last.normalize() + pd.offsets.MonthBegin():
        raise ValueError("Test months must follow the initial bank and fit within the supplied series")
    return pd.date_range(start, stop, freq="MS", inclusive="left")


def add_holdout_options(parser):
    parser.add_argument("--test-start", help="First held-out month, YYYY-MM")
    parser.add_argument("--test-stop", help="Exclusive end month, YYYY-MM")
