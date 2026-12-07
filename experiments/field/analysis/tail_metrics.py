"""Aggregate realized losses on complete local days of a field replay.

Keep the source logs and derived tables with the restricted data.
CVaR is the average over the specified upper tail of the empirical distribution,
with fractional mass when the number of observations times the tail probability
is not an integer.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restricted_io import private_path

import numpy as np
import pandas as pd


ZONE = "Asia/Shanghai"
CONFIDENCE_LEVELS = (0.90, 0.95, 0.975)
BLOCK_LENGTHS = (1, 3, 7)
METRICS = ("cumulative_kwh", "reverse_energy_kwh", "above_reference_kwh", "reverse_peak_kw")
KEYS = ["power_kw", "capacity_kwh", "policy"]


def read_complete_days(source):
    """Check time alignment, form an observed no-battery reference, and aggregate."""
    tables = [pd.read_csv(path) for path in sorted(source.glob("steps_*.csv"))]
    if not tables:
        raise ValueError(f"No replay trajectories found in {source}")
    data = pd.concat(tables, ignore_index=True)
    data["timestamp"] = pd.to_datetime(data.timestamp, utc=True).dt.tz_convert(ZONE)
    if data.empty or not data.timestamp.eq(data.timestamp.dt.floor("30min")).all():
        raise ValueError("Expected observations on the local half-hour grid")
    if data.duplicated(["timestamp", *KEYS]).any():
        raise ValueError("Each policy must have one observation per available interval")
    configurations = data[KEYS].drop_duplicates()
    if (set(configurations.policy) != {"cumulative", "peak", "dual"}
            or not configurations.power_kw.eq(50.).all()
            or not configurations.capacity_kwh.eq(100.).all()):
        raise ValueError("Expected the 50 kW / 100 kWh trajectories for all three policies")
    aligned = data.groupby("timestamp", sort=False)
    if not aligned.size().eq(len(configurations)).all():
        raise ValueError("Policies must cover identical time intervals")
    for field in ("pre_dispatch_kw", "threshold_kw"):
        if data[field].isna().any() or not aligned[field].nunique().eq(1).all():
            raise ValueError(f"Policies must share one observed {field} at each interval")

    observed = data.drop_duplicates("timestamp").copy()
    observed["power_kw"], observed["capacity_kwh"], observed["policy"] = 0.0, 0.0, "no_battery"
    observed["export_kw"] = (-observed.pre_dispatch_kw).clip(lower=0.0)
    observed["export_kwh"] = 0.5 * observed.export_kw
    observed["import_excess_kwh"] = 0.5 * (observed.pre_dispatch_kw - observed.threshold_kw).clip(lower=0.0)
    data = pd.concat([data, observed], ignore_index=True)

    fields = ["export_kwh", "import_excess_kwh", "export_kw"]
    if not np.isfinite(data[fields].to_numpy()).all() or data[fields].lt(0.0).any().any():
        raise ValueError("Loss fields must contain finite nonnegative quantities")
    data["day"] = data.timestamp.dt.tz_localize(None).dt.normalize()
    daily = data.groupby([*KEYS, "day"], sort=True).agg(
        intervals=("timestamp", "size"),
        reverse_energy_kwh=("export_kwh", "sum"),
        above_reference_kwh=("import_excess_kwh", "sum"),
        reverse_peak_kw=("export_kw", "max"),
    )
    daily = daily.loc[daily.intervals.eq(48)].reset_index()
    daily["cumulative_kwh"] = daily.reverse_energy_kwh + daily.above_reference_kwh
    return daily


def empirical_cvar(values, confidence):
    values = np.asarray(values)
    tail_count = values.shape[-1] * (1.0 - confidence)
    descending = np.flip(np.sort(values, axis=-1), axis=-1)
    weights = np.clip(tail_count - np.arange(values.shape[-1]), 0.0, 1.0)
    return (descending * weights).sum(axis=-1) / tail_count


def aggregate_descriptives(daily, scopes):
    rows = []
    for scope, months in scopes.items():
        view = daily.loc[daily.day.dt.month.isin(months)]
        for (power, capacity, policy), sample in view.groupby(KEYS, sort=True):
            for metric in METRICS:
                values = sample[metric].to_numpy()
                for confidence in CONFIDENCE_LEVELS:
                    rows.append(dict(
                        scope=scope, power_kw=power, capacity_kwh=capacity, policy=policy,
                        metric=metric, days=len(values), confidence=confidence,
                        tail_day_equivalents=len(values) * (1.0 - confidence),
                        mean=values.mean(), median=np.median(values), maximum=values.max(),
                        quantile=np.quantile(values, confidence, method="inverted_cdf"),
                        empirical_cvar=empirical_cvar(values, confidence),
                    ))
    return pd.DataFrame(rows)


def moving_block_indices(dates, length, draws, rng):
    """Draw contiguous blocks within a month, leaving missing dates as gaps."""
    day_index = dates.to_numpy(dtype="datetime64[D]").astype(np.int64)
    candidates = np.arange(len(day_index) - length + 1)
    candidates = candidates[day_index[candidates + length - 1] - day_index[candidates] == length - 1]
    if len(candidates) == 0:
        return None
    n_blocks = (len(day_index) + length - 1) // length
    starts = rng.choice(candidates, size=(draws, n_blocks))
    return (starts[..., None] + np.arange(length)).reshape(draws, -1)[:, :len(day_index)]


def signed_pct(difference, baseline):
    return np.divide(100.0 * difference, baseline,
                     out=np.full_like(difference, np.nan, dtype=float), where=(baseline != 0.0))


def aggregate_differences(daily, draws, seed, scopes):
    rows = []
    rng = np.random.default_rng(seed)
    for scope, months in scopes.items():
        view = daily.loc[daily.day.dt.month.isin(months) & daily.policy.isin(["dual", "peak"])]
        for (power, capacity), sample in view.groupby(KEYS[0:2], sort=True):
            dual = sample.loc[sample.policy.eq("dual")].set_index("day").sort_index()
            peak = sample.loc[sample.policy.eq("peak")].set_index("day").sort_index()
            if peak.empty or not dual.index.equals(peak.index):
                raise ValueError("Dual and peak-only policies must have identical complete days")
            blocks = {month: np.flatnonzero(dual.index.month == month) for month in months}
            for length in BLOCK_LENGTHS:
                sampled = [moving_block_indices(dual.index[block], length, draws, rng)
                           for block in blocks.values()]
                if any(indices is None for indices in sampled):
                    continue
                bootstrap = np.concatenate([
                    block[indices] for block, indices in zip(blocks.values(), sampled, strict=True)
                ], axis=1)
                for metric in METRICS:
                    dual_values = dual[metric].to_numpy()
                    peak_values = peak[metric].to_numpy()
                    dual_cvar = empirical_cvar(dual_values, 0.95)
                    peak_cvar = empirical_cvar(peak_values, 0.95)
                    cvar_difference = dual_cvar - peak_cvar
                    boot_peak = empirical_cvar(peak_values[bootstrap], 0.95)
                    boot_difference = empirical_cvar(dual_values[bootstrap], 0.95) - boot_peak
                    absolute_interval = np.quantile(boot_difference, [0.025, 0.975])
                    relative_draws = signed_pct(boot_difference, boot_peak)
                    relative_interval = np.nanquantile(relative_draws, [0.025, 0.975])
                    rows.append(dict(
                        scope=scope, power_kw=power, capacity_kwh=capacity, metric=metric,
                        days=len(dual_values), block_days=length, replicates=draws,
                        peak_only_cvar95=peak_cvar, dual_cvar95=dual_cvar,
                        difference=cvar_difference, signed_difference_pct=signed_pct(cvar_difference, peak_cvar),
                        difference_p025=absolute_interval[0], difference_p975=absolute_interval[1],
                        signed_difference_pct_p025=relative_interval[0],
                        signed_difference_pct_p975=relative_interval[1],
                    ))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2630)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    args.source = private_path(args.source)
    args.output = private_path(args.output)
    daily = read_complete_days(args.source)
    if daily.empty or daily.day.dt.year.nunique() != 1:
        parser.error("Provide complete replay days from one calendar year")
    months = tuple(sorted(daily.day.dt.month.unique()))
    labels = {m: pd.Timestamp(year=2000, month=m, day=1).strftime("%b") for m in months}
    scopes = {}
    for subset in (months, months[1:]):
        if len(subset) > 1:
            scopes[f"{labels[subset[0]]}-{labels[subset[-1]]}"] = subset
    scopes.update({labels[m]: (m,) for m in months})
    descriptives = aggregate_descriptives(daily, scopes)
    differences = aggregate_differences(daily, args.draws, args.seed, scopes)
    args.output.mkdir(parents=True, exist_ok=True)
    descriptives.to_csv(args.output / "daily_loss_tail.csv", index=False)
    differences.to_csv(args.output / "paired_cvar95_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
