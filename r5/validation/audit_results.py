#!/usr/bin/env python3
"""Independently verify and summarize matched R5 numerical certificates."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


ARM = "method"
CASE = ["site", "origin"]
DESIGN = ["panel", "sample", "paths", "budget_s", "repeat"]
BOUNDS = [f"{phase}_{side}" for phase in ("cutoff", "end") for side in ("lower", "upper")]
REQUIRED = {*CASE, *DESIGN, *BOUNDS, ARM, "elapsed_s", "strict_certificate"}
BOUND_SLACK = 1e-4


def tolerance(upper):
    return np.maximum(0.002, 1e-4 * np.abs(upper)) + 3e-6


def read_benchmark(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path, dtype={"site": str, "origin": str})
    absent = REQUIRED - set(rows)
    if absent:
        raise ValueError(f"Missing columns in {path.name}: {sorted(absent)}")
    if rows.empty or rows[list(REQUIRED)].isna().any().any():
        raise ValueError("Expected complete declared cases; use -inf for an unavailable lower bound.")
    if rows.duplicated(DESIGN + CASE + [ARM]).any():
        raise ValueError("Repeated method/case/deadline/replicate keys.")
    if not pd.api.types.is_bool_dtype(rows.strict_certificate):
        raise ValueError("strict_certificate must contain only true or false.")
    for col in ("elapsed_s", "budget_s", "cutoff_upper", "end_upper"):
        if not np.isfinite(rows[col]).all():
            raise ValueError(f"{col} must be finite for every issued case.")
    if rows.elapsed_s.le(0).any() or rows.budget_s.le(0).any():
        raise ValueError("Expected positive wall time and deadline for every case.")
    if rows["cutoff_lower"].eq(np.inf).any() or rows["end_lower"].eq(np.inf).any():
        raise ValueError("Positive infinite lower bound is incompatible with a finite feasible score.")
    if "release_s" in rows and (rows.release_s.lt(0) | rows.release_s.gt(rows.budget_s)).any():
        raise ValueError("An incumbent release was reported outside its deadline.")
    return rows


def verify_timing(rows: pd.DataFrame) -> None:
    by_deadline = rows.elapsed_s.le(rows.budget_s)
    qualifying = (rows.end_upper - rows.end_lower).le(tolerance(rows.end_upper))
    expected = by_deadline & qualifying
    if not rows.strict_certificate.eq(expected).all():
        mismatches = rows.loc[~rows.strict_certificate.eq(expected), DESIGN + CASE + [ARM]]
        raise ValueError(f"Inconsistent returned certification flags:\n{mismatches.head()}")
    if "finished_by_cutoff" in rows and not rows.finished_by_cutoff.eq(by_deadline).all():
        raise ValueError("Inconsistent return flags.")
    hit = rows.loc[rows.strict_certificate]
    if not (hit.cutoff_upper - hit.cutoff_lower).le(tolerance(hit.cutoff_upper) + 1e-7).all():
        raise ValueError("An on-time certificate is inconsistent with its cutoff bracket.")


def check_fixture_manifest(rows: pd.DataFrame, path: Path) -> None:
    manifest = pd.read_csv(path, dtype={"site": str, "origin": str})
    keys = ["sample", "site", "origin", "paths"]
    subset = rows.loc[rows["sample"].isin(manifest["sample"]), keys]
    if subset.empty:
        raise ValueError(f"No fixture labels match {path.name}")
    declared = set(manifest[keys].itertuples(index=False, name=None))
    for design, timed in subset.join(rows[DESIGN[3:]]).groupby(["sample", "budget_s", "repeat"]):
        sample = design[0]
        ran = set(timed[keys].itertuples(index=False, name=None))
        expected = {identity for identity in declared if identity[0] == sample}
        if ran != expected:
            raise ValueError(f"Open fixture manifest mismatch in {design}: {len(ran)} vs {len(expected)}")
    for digest in ("path_digest", "time_digest"):
        if digest in rows and digest in manifest:
            checked = rows.dropna(subset=[digest]).merge(manifest[keys + [digest]], on=keys)
            if len(checked) and not checked[f"{digest}_x"].eq(checked[f"{digest}_y"]).all():
                raise ValueError(f"Runners used inconsistent case {digest}.")


def bootstrap(values: pd.Series, days: int, draws: int, rng):
    if values.empty:
        return np.nan, np.nan, 0
    origin = pd.to_datetime(values.index.get_level_values("origin"), utc=True, format="mixed")
    # Calendar date matches both CoSSMic foreground issue times in UTC and the
    # UMass local archive clock interpreted as a date, without pooling repeats.
    date = origin.tz_localize(None).normalize()
    if days == 1:
        blocks = date
    elif days == 7:
        blocks = date.to_period("W-SUN")
    elif days == 14:
        blocks = ((date - pd.Timestamp("1970-01-05")).days // 14)
    else:
        raise ValueError("Use a 1-, 7-, or 14-day issue block.")
    groups = [s.to_numpy() for _, s in values.groupby(blocks)]
    if len(groups) < 2:
        return np.nan, np.nan, len(groups)
    indices = rng.integers(len(groups), size=(draws, len(groups)))
    medians = np.array([np.median(np.concatenate([groups[i] for i in draw])) for draw in indices])
    lo, hi = np.quantile(medians, (0.025, 0.975))
    return float(lo), float(hi), len(groups)


def interval_check(wide: pd.DataFrame, phase: str) -> float:
    defect = wide[f"{phase}_lower"].max(axis=1) - wide[f"{phase}_upper"].min(axis=1)
    max_defect = float(max(0, defect.max()))
    if max_defect > BOUND_SLACK:
        issue = defect.idxmax()
        raise ValueError(f"Cross-arm bounds contradict at {issue}, {phase}: {max_defect:g} units.")
    return max_defect


def quantile(series, q=.5):
    available = series.dropna()
    return available.quantile(q) if len(available) else np.nan


def arm_statistics(rows: pd.DataFrame) -> dict:
    hits = rows.strict_certificate
    finite = np.isfinite(rows.cutoff_lower)
    gap = (rows.cutoff_upper - rows.cutoff_lower).where(finite).clip(lower=0)
    gap_ratio = gap / tolerance(rows.cutoff_upper)
    wall = 1000 * rows.elapsed_s
    return dict(
        issued=len(rows),
        certified=int(hits.sum()),
        certified_fraction=float(hits.mean()),
        returned_late=int(rows.elapsed_s.gt(rows.budget_s).sum()),
        elapsed_p50_ms=quantile(wall), elapsed_p90_ms=quantile(wall, .9),
        hit_elapsed_p50_ms=quantile(wall[hits]), hit_elapsed_p90_ms=quantile(wall[hits], .9),
        finite_cutoff_lower=int(finite.sum()),
        cutoff_upper_median=rows.cutoff_upper.median(),
        cutoff_gap_median=quantile(gap), cutoff_gap_p90=quantile(gap, .9),
        cutoff_gap_in_tolerances_median=quantile(gap_ratio),
        cutoff_gap_in_tolerances_p90=quantile(gap_ratio, .9),
    )


def paired_statistics(wide, reference, candidate, *, draws, rng):
    hit = wide.strict_certificate
    joint = hit[reference] & hit[candidate]
    ratios = wide.elapsed_s.loc[joint, candidate] / wide.elapsed_s.loc[joint, reference]
    delta_upper = (wide.cutoff_upper[candidate] - wide.cutoff_upper[reference])
    pair = dict(
        reference=reference, candidate=candidate, issued=len(wide),
        reference_certified=int(hit[reference].sum()), candidate_certified=int(hit[candidate].sum()),
        candidate_only=int((hit[candidate] & ~hit[reference]).sum()),
        reference_only=int((hit[reference] & ~hit[candidate]).sum()),
        jointly_certified=int(joint.sum()), median_paired_ratio=quantile(ratios),
        p90_paired_ratio=quantile(ratios, .9),
        paired_cutoff_upper_delta_median=delta_upper.median(),
        paired_cutoff_upper_delta_p10=delta_upper.quantile(.1),
        paired_cutoff_upper_delta_p90=delta_upper.quantile(.9),
    )
    for days in (1, 7, 14):
        lo, hi, blocks = bootstrap(ratios, days, draws, rng)
        pair.update({f"block_{days}d_clusters": blocks, f"block_{days}d_lo": lo, f"block_{days}d_hi": hi})
    return pair


def summarize(rows, baseline=None, draws=3000, by_site=False):
    verify_timing(rows)
    rng = np.random.default_rng(20261206)
    summaries, comparisons, checks = [], [], []
    for design, group in rows.groupby(DESIGN, sort=True):
        label = dict(zip(DESIGN, design, strict=True))
        arms = sorted(group[ARM].unique())
        if len(arms) < 2:
            raise ValueError(f"No comparison in {label}")
        if baseline is not None and baseline not in arms:
            raise ValueError(f"Missing declared baseline {baseline!r} in {label}")
        pairs = list(combinations(arms, 2)) if baseline is None else [(baseline, arm) for arm in arms if arm != baseline]
        populations = [("all", group)]
        if by_site and group.site.nunique() > 1:
            populations.extend((site, data) for site, data in group.groupby("site"))
        for population, timed in populations:
            wide = timed.pivot(index=CASE, columns=ARM)
            if wide.strict_certificate.isna().any().any():
                raise ValueError(f"Unmatched case in {label} / {population}")
            record = label | {"population": population}
            checks.append(record | dict(windows=len(wide), arms=len(arms),
                                        cutoff_defect=interval_check(wide, "cutoff"), end_defect=interval_check(wide, "end")))
            for arm, arm_rows in timed.groupby(ARM):
                summaries.append(record | {"arm": arm} | arm_statistics(arm_rows))
            for reference, candidate in pairs:
                comparisons.append(record | paired_statistics(wide, reference, candidate, draws=draws, rng=rng))
    return pd.DataFrame(summaries), pd.DataFrame(comparisons), pd.DataFrame(checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--by-site", action="store_true")
    parser.add_argument("--draws", type=int, default=3000)
    args = parser.parse_args()
    if args.draws < 500:
        parser.error("Use at least 500 cluster bootstrap draws.")
    rows = read_benchmark(args.input)
    if args.manifest:
        check_fixture_manifest(rows, args.manifest)
    summary, paired, checks = summarize(rows, args.baseline, args.draws, args.by_site)
    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "deadline_summary.csv", index=False)
    paired.to_csv(args.out / "paired_summary.csv", index=False)
    checks.to_csv(args.out / "matched_audit.csv", index=False)
    status = dict(rows=len(rows), matched_groups=len(checks), max_cutoff_defect=checks.cutoff_defect.max(),
                  max_end_defect=checks.end_defect.max(), bootstrap_draws=args.draws)
    (args.out / "audit.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
