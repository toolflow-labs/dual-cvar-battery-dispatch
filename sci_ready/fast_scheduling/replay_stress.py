"""Rebenchmark prior Site 2 high-gap windows using frozen archived SOC."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bold_forecast.causal_transport import HALF_HOUR, ScenarioTransport
from certified_solvers import METHODS
from prepare_panel import DEFAULT_SOURCE
from replay_panel import row
from pilot_work.recourse_pilot import buy_tariff

HERE = Path(__file__).resolve().parent


def freeze(source, folder, take):
    old = pd.read_csv(source / "followup_mipspeed/stress_replay_final/closed_loop.csv",
                      parse_dates=["timestamp"])
    old = old.loc[(old.method == "polished_hull") & old.assessed].copy()
    old["old_relative_gap"] = (old.predicted_obj - old.predicted_lb) / old.predicted_obj.abs().clip(lower=1.)
    old = old.sort_values(["old_relative_gap", "timestamp"], ascending=[False, True]).head(take)
    material = source / "pilot_inputs/materials"
    forecast = material / "forecast_release_v1(7)/forecast_release_v1"
    model = ScenarioTransport(forecast, material / "stage5")
    index = model.test_lookup.loc[old.timestamp - HALF_HOUR].to_numpy(int)
    scenarios = np.stack([model.scenarios(i)["c4"] for i in index])
    target = model.times[index]
    actual = model.truth1[index]
    np.testing.assert_allclose(actual, old.net_load_kw, atol=1e-7, rtol=1e-10)
    old[["timestamp", "before_kwh", "old_relative_gap"]].to_csv(folder / "selection.csv", index=False)
    np.savez_compressed(folder / "inputs.npz", c4=scenarios, target=target, actual=actual,
                        initial=old.before_kwh.to_numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="R2 root for re-freezing")
    parser.add_argument("--inputs", type=Path, default=HERE / "stress/inputs.npz")
    parser.add_argument("--output", type=Path, default=HERE / "stress")
    parser.add_argument("--freeze", action="store_true", help="Rebuild the archived selection using R2")
    parser.add_argument("--take", type=int, default=12)
    parser.add_argument("--limit", type=float, default=1.25)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        freeze(args.source, args.output, args.take)
    fixture = args.output / "inputs.npz" if args.freeze else args.inputs
    with np.load(fixture, allow_pickle=False) as data:
        scenarios, target, actual, states = (data[key][:args.take] for key in ("c4", "target", "actual", "initial"))
    rows = []
    for i, start in enumerate(states):
        order = METHODS[i % len(METHODS):] + METHODS[:i % len(METHODS)]
        buy = buy_tariff(target[i])[0]
        for method in order:
            rows.append(row(method, 0, i, start, target[i], scenarios[i], actual[i], buy,
                            args.limit, "prior_high_gap", capacity=100.))
        print(f"Stress windows: {i + 1}/{len(states)}", flush=True)
    pd.DataFrame(rows).to_csv(args.output / "trace.csv", index=False)


if __name__ == "__main__":
    main()
