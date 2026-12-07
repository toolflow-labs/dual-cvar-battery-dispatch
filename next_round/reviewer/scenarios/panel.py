"""Independent CoSSMic test panel with documented causal 30-minute inputs."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT / "topic_pilot/causal_control/data"
SITES = ("residential3", "residential6")
TARGET_SLOTS = (17, 35)
HORIZON = 48
LOOKBACK = 4
HISTORICAL_RADIUS = 2
POWER_SCALE = 50.
SOFT_IMPORT = 1.7
SAMPLE_LEVELS = (400, 800)


def hash_array(x):
    return hashlib.sha256(np.ascontiguousarray(x).view(np.uint8)).hexdigest()


def load(site):
    source = SOURCE / f"{site}_complete_days.csv.gz"
    minute = pd.read_csv(source, parse_dates=["utc_timestamp"]).set_index("utc_timestamp")
    assert minute.index.is_unique and minute.index.is_monotonic_increasing
    assert np.all(minute.index.second == 0) and np.isfinite(minute).all().all()
    # Preserve meter corrections before aggregation for energy conservation.
    assert (minute.pv_kwh >= 0.).all()
    meter = minute.resample("30min").agg(["sum", "count"])
    columns = ["load_kwh", "pv_kwh"]
    complete = meter.loc[:, (slice(None), "count")].min(axis=1) == 30
    power = meter.loc[:, (slice(None), "sum")].droplevel(1, axis=1).mul(2.).where(complete)
    net = power.load_kwh - power.pv_kwh
    return source, net, int((minute.load_kwh < 0).sum()), int((power.load_kwh < 0).sum())


class AnalogHistory:
    """Rank complete historical 24-hour paths near the release clock time."""

    def __init__(self, net, timezone='Europe/Berlin'):
        self.net = net
        self.windows = np.lib.stride_tricks.sliding_window_view(net.to_numpy(), HORIZON + LOOKBACK)
        self.ready = np.isfinite(self.windows).all(axis=1)
        self.origin = np.arange(LOOKBACK, len(net) - HORIZON + 1)
        local = net.index if timezone is None else net.index.tz_convert(timezone)
        self.local = local
        self.slot = np.array(local.hour * 2 + local.minute // 30)
        self.weekend = np.array(local.dayofweek >= 5)

    def eligible(self, now):
        slot = self.slot[now]
        shift = np.abs(self.slot[self.origin] - slot)
        return self.origin[self.ready & (shift <= HISTORICAL_RADIUS) & (self.origin + HORIZON <= now)]

    def forecast(self, now, amount):
        past = self.eligible(now)
        shapes = self.windows[past - LOOKBACK, :LOOKBACK]
        observed = self.windows[now - LOOKBACK, :LOOKBACK]
        if not len(past) or not np.isfinite(observed).all():
            return None
        norm = max(.2, np.quantile(np.abs(shapes), .75))
        distance = (np.abs(shapes - observed) @ np.array([.15, .2, .25, .4]) / norm
                    + .07 * (self.weekend[past] != self.weekend[now]))
        ranked = past[np.argsort(distance, kind="stable")]
        forecast = self.windows[ranked - LOOKBACK, LOOKBACK:]
        _, first = np.unique(forecast, axis=0, return_index=True)
        selected = ranked[np.sort(first)[:amount]]
        if len(selected) < amount:
            return None
        assert np.max(selected) + HORIZON <= now
        forecast = self.windows[selected - LOOKBACK, LOOKBACK:]
        return forecast, selected, len(first)


def build(site, net):
    history = AnalogHistory(net)
    panels = {}
    for level in SAMPLE_LEVELS:
        records = []
        for now in history.origin:
            if not history.ready[now - LOOKBACK] or history.slot[now] not in TARGET_SLOTS:
                continue
            if len(history.eligible(now)) < level:
                continue
            found = history.forecast(now, level)
            if found is None:
                continue
            records.append((int(now), *found))
        dates = np.unique([history.local[rec[0]].strftime("%Y-%m-%d") for rec in records])
        if len(dates) > 24:
            # Cover the entire eligible calendar using an outcome-independent rule.
            pick = set(dates[np.linspace(0, len(dates) - 1, 24).round().astype(int)])
            records = [row for row in records if history.local[row[0]].strftime("%Y-%m-%d") in pick]
        panels[level] = records
    return history, panels


def as_local(history, indices):
    return history.local[indices].tz_localize(None).to_numpy()


def output_panel(directory):
    directory.mkdir(parents=True, exist_ok=True)
    ledger = []
    provenance = []
    audit = []
    for site in SITES:
        source, net, negative_minutes, negative_intervals = load(site)
        history, subsets = build(site, net)
        provenance.append(dict(
            site=site, path=str(source.relative_to(ROOT)),
            sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            first_utc=str(net.index[0]), last_utc=str(net.index[-1]),
            observed_halfhours=int(net.notna().sum()), missing_halfhours=int(net.isna().sum()),
            negative_load_minutes=negative_minutes, negative_load_halfhours=negative_intervals,
            negative_halfhours=int((net < 0).sum()),
            above_reference_import=int((net > SOFT_IMPORT).sum()),
        ))
        for level, records in subsets.items():
            if not records:
                continue
            parts = {key: [] for key in ("panel", "target", "actual", "origins", "last_read")}
            for now, paths, past, eligible in records:
                targets = np.arange(now, now + HORIZON)
                actual = net.iloc[targets].to_numpy()
                assert np.isfinite(actual).all()
                sample_dates = history.local[past].strftime("%Y-%m-%d")
                _, counts = np.unique(sample_dates, return_counts=True)
                chronology = net.index[past].asi8
                report = dict(
                    site=site, scenarios=level, origin_utc=str(net.index[now]),
                    origin_local=str(history.local[now]), issue_slot=history.slot[now],
                    eligible_paths=eligible, source_days=len(counts),
                    source_day_kish_ess=level**2 / (counts @ counts),
                    latest_path_end_utc=str(net.index[past.max() + HORIZON - 1]),
                    historical_path_sha256=hash_array(chronology),
                    scenario_matrix_sha256=hash_array(paths),
                    actual_export_step_fraction=np.mean(actual < 0.),
                    actual_import_above_reference_fraction=np.mean(actual > SOFT_IMPORT),
                    scenario_export_step_fraction=np.mean(paths < 0.),
                    scenario_import_above_reference_fraction=np.mean(paths > SOFT_IMPORT),
                    coverage_90=np.mean((actual >= np.quantile(paths, .05, axis=0)) &
                                        (actual <= np.quantile(paths, .95, axis=0))),
                    median_mae_kw=np.mean(np.abs(np.median(paths, axis=0) - actual)),
                )
                ledger.append(report)
                parts["panel"].append(paths * POWER_SCALE)
                parts["target"].append(as_local(history, targets))
                parts["actual"].append(actual)
                parts["origins"].append(net.index[now].isoformat())
                parts["last_read"].append(net.index[past.max() + HORIZON - 1].isoformat())
            # Prefix reconstruction removes the issuing time and all future measurements.
            for idx in np.linspace(0, len(records) - 1, min(6, len(records))).round().astype(int):
                now, paths, past, _ = records[idx]
                masked = net.copy()
                masked.iloc[now:] = np.nan
                fresh = AnalogHistory(masked).forecast(now, level)
                assert fresh is not None
                np.testing.assert_array_equal(fresh[0], paths)
                np.testing.assert_array_equal(fresh[1], past)
                audit.append(dict(site=site, scenarios=level, origin_utc=str(net.index[now]),
                                  check="future_removed", matrix_sha256=hash_array(paths)))
            np.savez_compressed(directory / f"{site}_{level}.npz",
                                **{key: np.array(values) for key, values in parts.items()})
    pd.DataFrame(ledger).to_csv(directory / "issuance.csv", index=False)
    pd.DataFrame(provenance).to_csv(directory / "provenance.csv", index=False)
    pd.DataFrame(audit).to_csv(directory / "causality_audit.csv", index=False)
    print(pd.DataFrame(ledger).groupby(["site", "scenarios"]).size().to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "panel")
    output_panel(parser.parse_args().out)


if __name__ == "__main__":
    main()
