"""Plot the high-export case from the 50 kW / 100 kWh field replay logs."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from restricted_io import private_path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


POLICIES = ("cumulative", "dual", "peak")
STEP = pd.Timedelta(minutes=30)
LOCAL_TIME = "Asia/Shanghai"
POWER_KW = 50
ENERGY_KWH = 100


def read_replays(folder):
    traces = {}
    for policy in POLICIES:
        suffix = f"{POWER_KW}_{ENERGY_KWH}_{policy}"
        run = json.loads((folder / f"manifest_{suffix}.json").read_text())
        if run["per_solve_budget_s"] != 6.0 or run["policy"] != policy:
            raise ValueError(f"Unexpected policy or solve budget in {suffix}")
        trace = pd.read_csv(folder / f"steps_{suffix}.csv")
        trace.index = pd.to_datetime(trace.pop("timestamp"), utc=True).dt.tz_convert(LOCAL_TIME)
        if not trace.index.is_monotonic_increasing or not trace.index.is_unique:
            raise ValueError(f"Expected unique, ordered time steps in {suffix}")
        if trace.certificate.ne(trace.scenario_fingerprint.notna()).any():
            raise ValueError(f"An issued optimization is uncertified in {suffix}")
        if not trace.power_kw.eq(POWER_KW).all() or not trace.capacity_kwh.eq(ENERGY_KWH).all():
            raise ValueError(f"Unexpected capacity in {suffix}")
        np.testing.assert_allclose(
            trace.post_dispatch_kw,
            trace.pre_dispatch_kw + trace.charge_kw - trace.discharge_kw,
            atol=3e-8,
            rtol=0,
        )
        np.testing.assert_allclose(trace.export_kw, (-trace.post_dispatch_kw).clip(lower=0),
                                   atol=3e-8, rtol=0)
        traces[policy] = trace

    first = traces["cumulative"]
    for other in traces.values():
        pd.testing.assert_frame_equal(first[["pre_dispatch_kw", "threshold_kw"]],
                                      other[["pre_dispatch_kw", "threshold_kw"]])
    return traces


def select_case(traces):
    cumulative = traces["cumulative"]
    complete = []
    for day, rows in cumulative.groupby(cumulative.index.normalize()):
        expected = pd.date_range(day, periods=48, freq=STEP)
        if rows.index.equals(expected):
            complete.append(rows)
    if not complete:
        raise ValueError("No complete field day is available")
    event = pd.concat(complete).export_kw.idxmax()
    grid = pd.date_range(event.normalize(), periods=48, freq=STEP)
    days = {policy: trace.loc[grid] for policy, trace in traces.items()}
    threshold = days["cumulative"].threshold_kw
    if threshold.nunique() != 1:
        raise ValueError("The field day must have a single soft import reference")
    reference = float(threshold.iloc[0])
    for trace in days.values():
        np.testing.assert_allclose(trace.soc_before_kwh.to_numpy()[1:],
                                   trace.soc_after_kwh.to_numpy()[:-1], atol=2e-6, rtol=0)
    return event, days, reference, len(complete)


def summarize(event, days, reference, complete_count):
    baseline = float(days["cumulative"].loc[event, "pre_dispatch_kw"])
    policies = [{
        "policy": "no_battery", "exchange_kw": baseline, "export_kw": max(0.0, -baseline),
    }]
    for policy in POLICIES:
        row = days[policy].loc[event]
        policies.append({
            "policy": policy,
            "exchange_kw": float(row.post_dispatch_kw),
            "export_kw": float(row.export_kw),
            "charge_kw": float(row.charge_kw),
            "discharge_kw": float(row.discharge_kw),
            "soc_at_start_pct": float(100 * row.soc_before_kwh / ENERGY_KWH),
            "soc_at_end_pct": float(row.soc_after_pct),
            "certified": bool(row.certificate),
        })
    return {
        "case_id": "representative",
        "month": event.month,
        "selection": "Earliest interval attaining the maximum cumulative-only export among complete days",
        "complete_days_considered": complete_count,
        "event_start_local_time": event.strftime("%H:%M"),
        "event_end_local_time": (event + STEP).strftime("%H:%M"),
        "utc_offset": "+08:00",
        "soft_import_reference_kw": reference,
        "rated_power_kw": POWER_KW,
        "capacity_kwh": ENERGY_KWH,
        "per_solve_budget_s": 6,
        "policies": policies,
    }


def plot(event, days, reference, output):
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.axisbelow": True,
    })
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(6.35, 5.2), layout="constrained",
                             gridspec_kw={"height_ratios": [1.35, 1, 1]})
    edges = np.arange(49) / 2
    hour = (event - event.normalize()).total_seconds() / 3600
    for axis, label in zip(axes, ("(a)", "(b)", "(c)")):
        axis.axvspan(hour, hour + 0.5, color="0.82", alpha=0.55, linewidth=0, zorder=0)
        axis.grid(axis="y", color="0.91", linewidth=0.55)
        axis.text(-0.09, 1.03, label, transform=axis.transAxes, va="bottom", fontweight="bold")
        axis.set_xlim(0, 24)
        axis.set_xticks(np.arange(0, 25, 4))
    grid, battery, soc = axes
    grid.axhline(0, lw=0.6, color="0.60")
    grid.axhline(reference, lw=0.8, linestyle="--", color="0.40")
    grid.annotate(f"$I$ = {reference:.2f} kW", xy=(23.8, reference),
                  xytext=(0, 3), textcoords="offset points", ha="right", va="bottom",
                  fontsize=7.5, color="0.30", bbox={"fc": "white", "ec": "none", "pad": 0.7})
    battery.axhline(0, lw=0.6, color="0.60")
    grid.stairs(days["cumulative"].pre_dispatch_kw, edges, baseline=None, color="0.30",
                linestyle=(0, (1, 1.45)), linewidth=1.25, label="Measured (no battery)")

    styles = (("cumulative", "#A84A15", (0, (4, 1.6)), "Cumulative-loss CVaR"),
              ("dual", "#005780", "-", "Dual CVaR"))
    for policy, color, line_style, label in styles:
        trace = days[policy]
        style = {"color": color, "linestyle": line_style, "linewidth": 1.15}
        grid.stairs(trace.post_dispatch_kw, edges, baseline=None, label=label, **style)
        battery.stairs(trace.charge_kw - trace.discharge_kw, edges, baseline=None, **style)
        energy = np.r_[trace.soc_before_kwh.iloc[0], trace.soc_after_kwh]
        soc.plot(edges, 100 * energy / ENERGY_KWH, **style)

    grid.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02),
                borderaxespad=0, handlelength=2.3, columnspacing=1.3)
    grid.set_ylabel("Grid exchange (kW)")
    battery.set_ylabel("Battery power (kW)")
    battery.set_ylim(-55, 55)
    battery.set_yticks([-50, -25, 0, 25, 50])
    soc.set_ylabel("Battery SOC (%)")
    soc.set_ylim(0, 100)
    soc.set_yticks([10, 30, 50, 70, 90])
    soc.set_xlabel("Local time on representative replay day (h)")
    fig.savefig(output, metadata={"Title": "Representative field replay day", "CreationDate": None})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory containing the private replay logs and manifests")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    args.folder = private_path(args.folder)
    args.out = private_path(args.out)
    args.summary = private_path(args.summary)
    event, days, reference, complete_count = select_case(read_replays(args.folder))
    plot(event, days, reference, args.out)
    args.summary.write_text(json.dumps(summarize(event, days, reference, complete_count), indent=2) + "\n")


if __name__ == "__main__":
    main()
