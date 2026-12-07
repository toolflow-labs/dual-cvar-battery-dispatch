"""Time-disjoint 400/800-scenario comparison on identical forecast issuances."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from run_risk_redesign import summarize
from structured_cvar import AGG_PREFIX, AGG_SCAN, PATH_SCAN, exact_benders, synergy
from run_prefix_direct import phase_jobs, prepare, run
from common_panel import replay, write_jobs


def later_dates(main, held):
    previously_used = {case[1][:10] for _, case in main + held}
    calendar = pd.date_range("2016-09-01", "2016-12-12")
    dates = [date.strftime("%Y-%m-%d") for date in calendar if date.weekday() in (0, 3)]
    used, exclusions = [], []
    for site in ("c", "f"):
        series = replay.complete_series(site)
        for date in dates:
            if date in previously_used:
                continue
            for slot in replay.ISSUE_SLOTS:
                try:
                    _, _, paths, targets, origin = replay.choose_paths(series, date, slot)
                except (AssertionError, KeyError) as error:
                    exclusions.append(dict(site=site, date=date, slot=slot, reason=type(error).__name__))
                    continue
                for count in (400, 800):
                    case = (site, str(series.index[origin]), paths[:count], targets, replay.LIMIT)
                    used.append((f"new_{count}", "scale", case))
    return used, exclusions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpus", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original_main, original_held = prepare()
    panel, excluded = later_dates(original_main, original_held)
    assert len(panel) >= 24 and len(panel) % 2 == 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(excluded, columns=["site", "date", "slot", "reason"]).to_csv(
        args.out.with_name(args.out.stem + "_excluded.csv"), index=False)
    print(f"{len(panel) // 2} new issuances, {len(excluded)} unavailable.", flush=True)
    arms = (PATH_SCAN, AGG_SCAN, AGG_PREFIX)
    replay.SOLVERS.update({arm: (exact_benders, synergy) for arm in arms})
    schedules = [(1, .25), (2, .25), (1, 1.25)]
    write_jobs(args.out, phase_jobs(panel, arms, schedules), run, args.cpus)
    summarize(args.out, baseline=AGG_SCAN)


if __name__ == "__main__":
    main()
