"""Build a chronological meter-quality-checked aggregate public transfer panel."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panel import AnalogHistory, HORIZON, LOOKBACK, SAMPLE_LEVELS, TARGET_SLOTS, hash_array

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
OUTPUT = HERE / "panel"
START_TAGGED = pd.Timestamp("2011-07-01")


def assemble():
    path = INPUTS / "ausgrid_site2.csv.gz"
    source = json.loads((INPUTS / "ausgrid_provenance.json").read_text())
    raw_csv = gzip.decompress(path.read_bytes())
    assert hashlib.sha256(raw_csv).hexdigest() == source["csv_sha256"]
    data = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    assert len(data) == 52608 and data.index.is_unique
    assert data.index.equals(pd.date_range(data.index[0], periods=len(data), freq="30min"))
    np.testing.assert_allclose(data.gc_kw + data.cl_kw, data.load_kw, rtol=0., atol=2e-8)
    np.testing.assert_allclose(data.load_kw - data.pv_kw, data.net_kw, rtol=0., atol=2e-8)
    included = (data.index >= START_TAGGED) & data.include_quality_sensitivity.eq(1)
    net = data.net_kw.where(included).loc[START_TAGGED:]
    threshold = float(net[data.split.eq("Calibration")].dropna().quantile(.95))
    assert np.isfinite(threshold) and threshold > 0.
    history = AnalogHistory(net, timezone=None)
    records = []
    audit = []
    for count in SAMPLE_LEVELS:
        output = {key: [] for key in ("panel", "target", "actual", "origins", "last_read", "limit")}
        for period in pd.period_range("2012-07", "2013-06", freq="M"):
            for center in (7, 21):
                dates = pd.date_range(period.start_time.normalize(), period.end_time.normalize(), freq="D")
                preferred = sorted(dates, key=lambda day: (abs(day.day - center), day))
                choice = None
                for day in preferred:
                    starts = [net.index.get_loc(day + pd.Timedelta(minutes=30 * slot)) for slot in TARGET_SLOTS]
                    if (max(starts) + HORIZON > len(net)
                            or not all(history.ready[start - LOOKBACK] for start in starts)):
                        continue
                    results = [history.forecast(start, count) for start in starts]
                    if not any(result is None for result in results):
                        choice = list(zip(starts, results, strict=True))
                        break
                assert choice is not None, (period, center, count)
                for now, (scenarios, origins, eligibility) in choice:
                    values = net.iloc[now:now + HORIZON].to_numpy()
                    future = net.copy()
                    future.iloc[now:] = np.nan
                    without_future = AnalogHistory(future, timezone=None).forecast(now, count)
                    np.testing.assert_array_equal(scenarios, without_future[0])
                    np.testing.assert_array_equal(origins, without_future[1])
                    dates = net.index[origins].normalize()
                    _, masses = np.unique(dates, return_counts=True)
                    interval = np.quantile(scenarios, [.05, .95], axis=0)
                    output["panel"].append(scenarios)
                    output["actual"].append(values)
                    output["target"].append(net.index[now:now + HORIZON].to_numpy())
                    output["origins"].append(str(net.index[now]))
                    output["last_read"].append(str(net.index[origins.max() + HORIZON - 1]))
                    output["limit"].append(threshold)
                    records.append(dict(
                        site="ausgrid_site2", scenarios=count, month=str(period), center=center,
                        origin_local=str(net.index[now]), eligible_paths=eligibility,
                        source_days=len(masses), source_day_kish_ess=count**2 / (masses @ masses),
                        last_realized_history=str(net.index[origins.max() + HORIZON - 1]),
                        scenario_matrix_sha256=hash_array(scenarios),
                        historical_path_sha256=hash_array(net.index[origins].asi8),
                        import_threshold_kw=threshold, actual_reverse_fraction=(values < 0.).mean(),
                        actual_import_fraction=(values > threshold).mean(),
                        scenario_reverse_fraction=(scenarios < 0.).mean(),
                        scenario_import_fraction=(scenarios > threshold).mean(),
                        coverage_90=((values >= interval[0]) & (values <= interval[1])).mean(),
                        median_mae_kw=np.mean(np.abs(np.median(scenarios, axis=0) - values)),
                    ))
                    audit.append(dict(scenarios=count, time=str(net.index[now]), future_removed=True,
                                      sha256=hash_array(scenarios)))
        assert len(output["panel"]) == 48 and len(set(output["origins"])) == 48
        np.savez_compressed(OUTPUT / f"ausgrid_site2_{count}.npz",
                            **{key: np.array(values) for key, values in output.items()})
    pd.DataFrame(records).to_csv(OUTPUT / "ausgrid_issuance.csv", index=False)
    pd.DataFrame(audit).to_csv(OUTPUT / "ausgrid_causality.csv", index=False)
    result = dict(csv_sha256=source["csv_sha256"], intervals=len(data), post_tagged_intervals=len(net),
                  post_tagged_nonactual=int(net.isna().sum()),
                  test_nonactual=int((data.split.eq("Final Test") & ~included).sum()),
                  import_threshold_kw=threshold, observed_load_max_kw=float(data.load_kw.max()),
                  observed_net_min_kw=float(data.net_kw.min()))
    (OUTPUT / "ausgrid_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    assemble()
