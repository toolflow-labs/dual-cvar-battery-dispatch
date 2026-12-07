"""Audit field timing pairs and export summary tables without measured traces."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restricted_io import month_start, private_path

import numpy as np
import pandas as pd

PROPOSED = "conditional_refit_recentered_tail"
ARMS = ["explicit_compact", "explicit_fixed_chain", "fixed_mode_refit_only",
        "explicit_morales_fixed_chain", "explicit_morales_fixed_chain_refit", PROPOSED]
PAIRS = ["explicit_compact", "explicit_fixed_chain", "fixed_mode_refit_only",
         "explicit_morales_fixed_chain_refit"]


def cluster_percentile_ratio(proposed, control, draws, *, seed=540):
    dates = proposed.index.get_level_values("timestamp").date
    blocks = [np.flatnonzero(dates == date) for date in np.unique(dates)]
    if len({len(block) for block in blocks}) != 1:
        raise ValueError("Expected balanced date clusters in paired timing design")
    ids = np.stack(blocks)
    rng = np.random.default_rng(seed)
    samples = ids[rng.integers(len(ids), size=(draws, len(ids)))].reshape(draws, -1)
    a = np.quantile(proposed.to_numpy()[samples], .9, axis=1)
    b = np.quantile(control.to_numpy()[samples], .9, axis=1)
    return np.percentile(a / b, [2.5, 97.5])


def audit(run):
    manifest = json.loads((run / "manifest.json").read_text())
    raw = pd.read_csv(run / "matched_arms.csv")
    test_start = month_start(manifest["test_month"].split()[0])
    month = test_start.month
    meta = {"month": month, "paths": int(manifest["paths"]),
            "power_kw": float(manifest["rated_battery_kw"]),
            "capacity_kwh": float(manifest["nameplate_battery_kwh"]),
            "budget_ms": 1e3 * float(manifest["budget_s"])}
    assert (meta["power_kw"], meta["capacity_kwh"]) == (50., 100.)
    raw["timestamp"] = pd.to_datetime(raw.origin).dt.tz_localize("Asia/Shanghai")
    assert raw.timestamp.ge(test_start).all() and raw.timestamp.lt(test_start + pd.offsets.MonthBegin()).all()
    key = ["repeat", "episode", "offset"]
    assert not raw.duplicated(key + ["arm"]).any()
    by_issue = raw.groupby(key)
    assert by_issue.arm.nunique().eq(6).all()
    for field in ("path_sha256", "state_before", "fallback_upper", "core"):
        assert by_issue[field].nunique().eq(1).all(), field
    assert raw.charge.max() <= meta["power_kw"] + 2e-5
    assert raw.discharge.max() <= meta["power_kw"] + 2e-5
    assert np.minimum(raw.charge, raw.discharge).max() <= 1e-7
    assert raw.state_after.between(.1 * meta["capacity_kwh"] - 2e-5, .9 * meta["capacity_kwh"] + 2e-5).all()
    np.testing.assert_allclose(raw.state_after, raw.state_before + .5 * (.95 * raw.charge - raw.discharge / .95),
                               atol=2e-5, rtol=0.)
    target = np.maximum(.002, 1e-4 * raw.end_upper.abs()) + 3e-6
    calculated = raw.elapsed_s.le(meta["budget_ms"] / 1e3) & (raw.end_upper - raw.end_lower).le(target + 2e-8)
    assert calculated.eq(raw.certified).all()
    return raw, meta


def summarize(run, *, draws):
    raw, meta = audit(run)
    frames = []
    for (repeat, warm), sample in raw.groupby(["repeat", "warm_seed"]):
        assert set(sample.arm) == set(ARMS)
        measures = sample.groupby("arm").agg(
            issues=("arm", "size"), timely=("certified", "sum"), median_s=("elapsed_s", "median"),
            elapsed_s_sum=("elapsed_s", "sum"),
            p90_s=("elapsed_s", lambda x: x.quantile(.9)), p95_s=("elapsed_s", lambda x: x.quantile(.95)),
            max_s=("elapsed_s", "max"), conditional_attempts=("conditional_attempts", "sum"),
            conditional_stops=("conditional_stopped", "sum"), modes_fixed=("mode_fixed", "sum"),
            promoted_variables=("promoted", "sum"),
        )
        measures = measures.assign(**meta, repeat=repeat, warm_seed=warm)
        frames.append(measures.reset_index())
    paired = []
    for repeat, sample in raw.loc[raw.warm_seed].groupby("repeat"):
        key = ["timestamp", "episode", "offset"]
        time = sample.pivot(index=key, columns="arm", values="elapsed_s")
        cert = sample.pivot(index=key, columns="arm", values="certified").astype(bool)
        for arm in PAIRS:
            common = cert[PROPOSED] & cert[arm]
            low, high = cluster_percentile_ratio(time[PROPOSED], time[arm], draws)
            paired.append(dict(**meta, repeat=repeat, control=arm, issues=len(time),
                               proposed_timely=int(cert[PROPOSED].sum()), control_timely=int(cert[arm].sum()),
                               gains=int((cert[PROPOSED] & ~cert[arm]).sum()),
                               losses=int((~cert[PROPOSED] & cert[arm]).sum()),
                               common_timely=int(common.sum()),
                               common_median_ratio=(time.loc[common, PROPOSED] / time.loc[common, arm]).median(),
                               p90_ratio=time[PROPOSED].quantile(.9) / time[arm].quantile(.9),
                               p90_ratio_low=low, p90_ratio_high=high))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=5000)
    opts = parser.parse_args()
    opts.runs = [private_path(run) for run in opts.runs]
    opts.dest = private_path(opts.dest)
    opts.dest.mkdir(exist_ok=True, parents=True)
    arm, pair = zip(*(summarize(run, draws=opts.draws) for run in opts.runs))
    arms = pd.concat(arm)
    arms.to_csv(opts.dest / "timing_arms.csv", index=False)
    pd.concat(pair).to_csv(opts.dest / "timing_paired.csv", index=False)
    warm = arms.loc[arms.warm_seed].rename(columns={"issues": "warm_issues", "timely": "certified"})
    group = ["paths", "power_kw", "capacity_kwh", "budget_ms", "repeat", "arm"]
    total = warm.groupby(group, as_index=False)[["warm_issues", "certified", "elapsed_s_sum"]].sum()
    total.to_csv(opts.dest / "matched_warm_time_sums.csv", index=False)
