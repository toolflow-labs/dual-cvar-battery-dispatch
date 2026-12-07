"""Audit the complete factorial and summarize common-cutoff paired contrasts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "condensed_inout"
CHAIN = "gap_budget_dual_soc_chain"
MORALES = "morales_explicit_control"
JOINT = "morales_explicit_adaptive_chain"
ARMS = (BASE, CHAIN, MORALES, JOINT)
CONTRASTS = ((CHAIN, BASE), (MORALES, BASE), (JOINT, MORALES),
             (JOINT, CHAIN), (CHAIN, MORALES), (JOINT, BASE))
FIXTURE = ["sample", "site", "origin", "paths"]
GROUP = ["sample", "budget_s", "repeat"]
KEYS = FIXTURE + ["budget_s", "repeat"]
CONTRACT = {("new_800", .125, 1): 92, ("new_800", .25, 1): 92,
            ("new_800", .25, 2): 92, ("new_800", 1.25, 1): 92,
            ("hard_800", .25, 1): 3, ("hard_800", 1.25, 1): 3,
            ("hard_800", 5., 1): 3}
ABS_TOL, REL_TOL, NUM_TOL = .002, 1e-4, 3e-6
EPS = 1e-4


def intervals(ratios, rng):
    blocks = [group.to_numpy() for _, group in ratios.groupby(ratios.index.get_level_values("origin").str[:10])]
    if len(blocks) < 5:
        return len(blocks), np.nan, np.nan
    medians = [np.median(np.concatenate([blocks[j] for j in rng.integers(len(blocks), size=len(blocks))]))
               for _ in range(3000)]
    return len(blocks), *np.quantile(medians, [.025, .975])


def percent_gap(upper, lower):
    gap = 100 * np.maximum(0., upper - lower) / np.maximum(1e-9, upper.abs())
    return pd.Series(np.where(np.isfinite(lower), gap, np.nan), index=upper.index)


def audit(data, windows, smoke):
    assert not data.duplicated(KEYS + ["method"]).any()
    assert set(data.method) == set(ARMS)
    assert set(data.paths) == {800}
    expected = (data.groupby(GROUP + ["method"]).origin.count()
                .unstack("method").loc[:, list(ARMS)])
    assert (expected.nunique(axis=1) == 1).all()
    observed = expected[BASE].to_dict()
    if not smoke:
        assert observed == CONTRACT, observed
    assert set(windows[FIXTURE].itertuples(index=False, name=None)) == set(
        data[FIXTURE].itertuples(index=False, name=None))
    assert all((group.order.to_list() == list(range(len(ARMS)))) for _, group in data.groupby(KEYS, sort=False))
    assert (data.cutoff_upper <= data.idle_score + EPS).all()
    assert (data.end_upper <= data.cutoff_upper + EPS).all()
    assert (data.release_s <= data.budget_s).all()
    assert (data.cutoff_lower <= data.cutoff_upper + EPS).all()
    assert (data.end_lower <= data.end_upper + EPS).all()
    core_returns = data.elapsed_s <= data.budget_s
    final_gap = data.end_upper - data.end_lower
    tolerance = np.maximum(ABS_TOL, REL_TOL * data.end_upper.abs()) + NUM_TOL
    assert np.array_equal(core_returns, data.finished_by_cutoff)
    assert np.array_equal(core_returns & (final_gap <= tolerance + 1e-9), data.strict_certificate)
    if "cutoff_chain_lower" in data:
        has_chain = np.isfinite(data.cutoff_chain_lower)
        assert (data.loc[has_chain, "cutoff_chain_lower_s"] <= data.loc[has_chain, "budget_s"]).all()
        assert (data.cutoff_lower == np.maximum(data.cutoff_master_or_returned_lower, data.cutoff_chain_lower)).all()
        assert not has_chain[data.method.isin([BASE, MORALES])].any()
    interval = data.groupby(FIXTURE).agg(highest_lower=("end_lower", "max"),
                                         lowest_feasible=("end_upper", "min"))
    assert (interval.highest_lower <= interval.lowest_feasible + EPS).all(), interval
    combined = data.groupby(KEYS).agg(cutoff_lower=("cutoff_lower", "max"),
                                     cutoff_upper=("cutoff_upper", "min"))
    assert (combined.cutoff_lower <= combined.cutoff_upper + EPS).all(), combined
    return dict(panel_window_entries=len(windows),
                unique_window_keys=len(windows[["site", "origin", "paths"]].drop_duplicates()),
                complete_groups=len(expected), runs=len(data),
                full_objective_interval_checks=len(interval),
                matched_cutoff_interval_checks=len(combined),
                returned_after_budget=int((~core_returns).sum()),
                max_full_bound_violation=float(max(0., (interval.highest_lower - interval.lowest_feasible).max())),
                max_cutoff_bound_violation=float(max(0., (combined.cutoff_lower - combined.cutoff_upper).max())))


def summarize(data):
    summaries, paired, interactions = [], [], []
    rng = np.random.default_rng(20261206)
    for group, raw in data.groupby(GROUP, sort=True):
        tags = dict(zip(GROUP, group))
        frame = raw.pivot(index=["site", "origin", "paths"], columns="method",
                          values=["strict_certificate", "elapsed_s", "cutoff_upper", "cutoff_lower",
                                  "physical_cuts", "chain_stopped", "solver_calls"])
        hit = frame.strict_certificate.astype(bool)
        wall, upper, lower = (getattr(frame, name).astype(float)
                              for name in ("elapsed_s", "cutoff_upper", "cutoff_lower"))
        gaps = pd.DataFrame({arm: percent_gap(upper[arm], lower[arm]) for arm in ARMS})
        best_released = upper.min(axis=1)
        for arm in ARMS:
            released_regret = 100 * (upper[arm] - best_released) / best_released.abs().clip(lower=1e-9)
            summaries.append(dict(tags, method=arm, windows=len(frame), certified=int(hit[arm].sum()),
                                  chain_stops_certified=int(frame.chain_stopped[arm][hit[arm]].sum()),
                                  median_wall_certified_s=wall[arm][hit[arm]].median(),
                                  median_calls=frame.solver_calls[arm].median(),
                                  median_physical_cuts=frame.physical_cuts[arm].median(),
                                  median_cutoff_gap_pct=gaps[arm].median(),
                                  missed_with_finite_gap=int(gaps[arm][~hit[arm]].notna().sum()),
                                  median_missed_cutoff_gap_pct=gaps[arm][~hit[arm]].median(),
                                  median_cutoff_regret_pct=released_regret.median(),
                                  p90_cutoff_regret_pct=released_regret.quantile(.9)))
        for candidate, control in CONTRASTS:
            both = hit[candidate] & hit[control]
            ratio = wall[candidate][both] / wall[control][both]
            blocks, lo, hi = intervals(ratio, rng)
            cutoff_difference = 100 * (upper[candidate] - upper[control]) / upper[control].abs().clip(lower=1e-9)
            paired.append(dict(tags, candidate=candidate, control=control, windows=len(frame),
                               candidate_hits=int(hit[candidate].sum()), control_hits=int(hit[control].sum()),
                               candidate_only=int((hit[candidate] & ~hit[control]).sum()),
                               control_only=int((hit[control] & ~hit[candidate]).sum()),
                               jointly_certified=int(both.sum()), median_ratio=ratio.median(),
                               date_blocks=blocks, date_ci_low=lo, date_ci_high=hi,
                               fraction_faster=(ratio < 1.).mean(),
                               median_cutoff_difference_pct=cutoff_difference.median(),
                               either_missed=int((~both).sum()),
                               median_cutoff_difference_either_missed_pct=cutoff_difference[~both].median()))
        all_hits = hit.all(axis=1)
        ratio = ((wall[JOINT] / wall[MORALES]) / (wall[CHAIN] / wall[BASE]))[all_hits]
        blocks, lo, hi = intervals(ratio, rng)
        interactions.append(dict(tags, windows=len(frame), all_certified=int(all_hits.sum()),
                                 median_interaction_ratio=ratio.median(), date_blocks=blocks,
                                 date_ci_low=lo, date_ci_high=hi))
    return [pd.DataFrame(x) for x in (summaries, paired, interactions)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    data = pd.read_csv(args.run)
    windows = pd.read_csv(args.run.with_name("factorial_windows.csv"))
    checks = audit(data, windows, args.smoke)
    checks.update({"window_short_milp_checks": len(pd.read_csv(args.run.with_name("factorial_short_milp.csv")))})
    args.run.with_name("factorial_audit.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    for suffix, frame in zip(("summary", "paired", "interaction"), summarize(data), strict=True):
        frame.to_csv(args.run.with_name(f"factorial_{suffix}.csv"), index=False)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
