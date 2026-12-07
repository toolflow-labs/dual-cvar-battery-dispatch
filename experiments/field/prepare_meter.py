"""Pair verified 15-minute active-power readings into half-hour observations."""

import argparse

from restricted_io import private_path, read_series


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    series = read_series(args.input, interval="15min")
    periods = series.resample("30min", label="left", closed="left")
    half_hour = periods.mean().where(periods.count().eq(2)).rename("net_kw")
    half_hour.index = half_hour.index.tz_localize(None).rename("timestamp")
    output = private_path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    half_hour.to_csv(output, mode="x")


if __name__ == "__main__":
    main()
