"""Reproducible day-block statistics for physical replay and common-state timing."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pilot_work.recourse_pilot import DT, EFFICIENCY

HERE = Path(__file__).resolve().parent
PASS_PCT = 0.10


def read_traces(folder):
    files = sorted(folder.glob("day_*.csv"))
    if len(files) != 12:
        raise ValueError(f"Expected 12 completed days in {folder}, found {len(files)}")
    return pd.concat([pd.read_csv(file) for file in files], ignore_index=True)


def statistics(frame, keys):
    rows = []
    for values, group in frame.groupby(keys[0] if len(keys) == 1 else keys, sort=True):
        values = (values,) if len(keys) == 1 else values
        gaps = group.gap_pct.replace(np.inf, np.nan).dropna()
        target = group.deadline_s.iloc[0]
        rows.append(dict(zip(keys, values, strict=True)) | {
            "n": len(group), "median_s": group.elapsed.median(), "p90_s": group.elapsed.quantile(.9),
            "p99_s": group.elapsed.quantile(.99), "max_s": group.elapsed.max(), "target_s": target,
            "met_deadline": int(group.deadline_met.sum()), "finite_lower": len(gaps),
            "met_tight": int(group.tight.sum()), "met_tight_and_deadline": int((group.tight & group.deadline_met).sum()),
            "met_point1percent": int((group.gap_pct <= PASS_PCT).sum()),
            "met_point1percent_and_deadline": int(((group.gap_pct <= PASS_PCT) & group.deadline_met).sum()),
            "median_gap_pct_if_finite": gaps.median(), "p90_gap_pct_if_finite": gaps.quantile(.9),
            "max_gap_pct_if_finite": gaps.max(), "max_abs_gap_if_finite": (group.objective-group.lower).replace(np.inf,np.nan).max(),
            "single_call": int((group.calls == 1).sum()), "median_calls": group.calls.median(),
            "first_conflict": int((group.first_conflicts > 0).sum()),
            "promoted_calls": int(((group.promoted > 0) & group.method.isin(("screen", "repair"))).sum()),
            "median_promoted_when_used": group.loc[group.promoted > 0, "promoted"].median(),
            "max_promoted": group.promoted.max(),
        })
    return pd.DataFrame(rows)


def aggregate_days(frame):
    rows = []
    for (day, method), group in frame.groupby(["day", "method"]):
        if len(group) != 48 or not np.array_equal(group.step, np.arange(48)):
            raise ValueError(f"Invalid sequence in {day} {method}")
        difference = group.after_kwh.iloc[-1] - group.before_kwh.iloc[0]
        rows.append(dict(day=day, method=method, date=group.timestamp.iloc[0][:10],
                         peak_export_kw=group.export_kw.max(), export_kwh=DT*group.export_kw.sum(),
                         import_kwh=DT*group.import_kw.sum(), added_export_kwh=DT*group.added_kw.sum(),
                         throughput_kwh=group.throughput_kwh.sum(), raw_trade=group.trading_index.sum(),
                         end_kwh=group.after_kwh.iloc[-1], change_kwh=difference,
                         adjusted_trade=group.trading_index.sum()-difference/EFFICIENCY,
                         median_s=group.elapsed.median(), tight=int(group.tight.sum()),
                         gap_le_point1=int((group.gap_pct <= PASS_PCT).sum())))
    return pd.DataFrame(rows)


def compare_replay(replay, days, pairs):
    elapsed = replay.pivot(index=["day", "step"], columns="method", values="elapsed")
    physical = [col for col in days.columns if col not in {"day", "method", "date", "median_s", "tight", "gap_le_point1"}]
    per_day = days.pivot(index="day", columns="method", values=physical)
    rng = np.random.default_rng(41261)
    daily_samples = rng.integers(0, 12, size=(10000, 12))
    rows = []
    for baseline, method in pairs:
        matched = (elapsed[baseline] / elapsed[method]).groupby(level="day").median().to_numpy()
        ratio = np.median(matched[daily_samples], axis=1)
        rows.append(dict(method=method, baseline=baseline, metric="paired_median_speedup_factor",
                         value=np.median(matched), lower=np.quantile(ratio, .025), upper=np.quantile(ratio, .975),
                         minimum_day=matched.min(), maximum_day=matched.max()))
        for metric in physical:
            difference = (per_day[metric][method] - per_day[metric][baseline]).to_numpy()
            samples = np.mean(difference[daily_samples], axis=1)
            rows.append(dict(method=method, baseline=baseline, metric=metric,
                             value=np.mean(difference), lower=np.quantile(samples, .025),
                             upper=np.quantile(samples, .975), minimum_day=difference.min(),
                             maximum_day=difference.max()))
    return pd.DataFrame(rows)


def common_state(bounds):
    candidates = []
    for (experiment, day, step), group in bounds.groupby(["experiment", "day", "step"]):
        best_upper = group.objective.min()
        best_lower = group.lower.max()
        if best_lower > best_upper + 1e-5:
            raise ValueError(f"Inconsistent cross-method certificate at {experiment}, {day}, {step}")
        for row in group.itertuples():
            candidates.append(dict(experiment=experiment, day=day, step=step, method=row.method,
                                   best_lower=best_lower, best_upper=best_upper,
                                   pct_over_best_available_upper=100*(row.objective-best_upper)/max(1., abs(best_upper)),
                                   pct_over_best_available_lower=100*(row.objective-best_lower)/max(1., abs(row.objective))))
    return pd.DataFrame(candidates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, default=HERE / "replay")
    parser.add_argument("--paired", type=Path, default=HERE / "paired")
    parser.add_argument("--shift", type=Path, default=HERE / "replay_shift")
    parser.add_argument("--stress", type=Path, default=HERE / "stress/trace.csv")
    parser.add_argument("--output", type=Path, default=HERE / "tables")
    args = parser.parse_args()
    replay = read_traces(args.replay)
    paired = read_traces(args.paired)
    days = aggregate_days(replay)
    pairs = [("warm", "screen"), ("lp3", "screen"), ("warm", "lp3"), ("repair", "screen")]
    args.output.mkdir(parents=True, exist_ok=True)
    frames = {
        "replay_methods": statistics(replay, ["method"]),
        "replay_days": days,
        "replay_day_block_effects": compare_replay(replay, days, pairs),
        "paired_methods": statistics(paired, ["experiment", "method"]),
        "paired_bounds": common_state(paired),
    }
    if args.shift.is_dir():
        shift = read_traces(args.shift)
        frames["rolling_warm_methods"] = statistics(shift, ["method"])
        frames["rolling_warm_day_block_effects"] = compare_replay(
            shift, aggregate_days(shift), [("strong", "screen"), ("shift", "screen")],
        )
    if args.stress.is_file():
        frames["prior_stress_methods"] = statistics(pd.read_csv(args.stress), ["method"])
    for name, table in frames.items():
        table.to_csv(args.output / f"{name}.csv", index=False)
    print(frames["replay_methods"].to_string(index=False))


if __name__ == "__main__":
    main()
