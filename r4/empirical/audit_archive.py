#!/usr/bin/env python3
"""Regenerate R4 empirical sensitivity checks without timing or editing R3."""

from __future__ import annotations

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


AB = Path("r2/experiments/ablation")
REVIEWER = Path("next_round/reviewer")
PRIMARY = AB / "primary.csv"
MANIFEST = AB / "primary_windows.csv"
WINDOW_KEYS = ["site", "origin"]
MATCH_KEYS = [*WINDOW_KEYS, "paths", "budget_s", "repeat"]
CONTROL = "condensed_inout"
FIXED = "grouped_dual_soc_chain"
ADAPTIVE = "gap_budget_dual_soc_chain"
EXTENSIVE_ARMS = ("extensive_cd_adaptive", "extensive_cd_reachable")
NESTED: tuple[tuple[str, Path, tuple[str, ...]], ...] = (
    ("fixed_chain", REVIEWER / "method/grouped_holdout.csv", (CONTROL, FIXED)),
    (
        "extensive",
        REVIEWER / "extensive/fresh.csv",
        ("compact_native_condensed_positive", *EXTENSIVE_ARMS),
    ),
    (
        "extensive_long",
        REVIEWER / "extensive/long.csv",
        ("compact_native_condensed_positive", *EXTENSIVE_ARMS),
    ),
)
RISK = REVIEWER / "scenarios/results/risk_scope_offline.csv"
RISK_SUMMARY = REVIEWER / "scenarios/results/risk_scope_offline_summary.csv"
DRAW_SEED = 20261207
DRAWS = 10_000
ANCHOR = pd.Timestamp("2016-08-29")


def matched_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Align all arms on identical case/budget/repetition keys."""
    wide = frame.pivot(index=MATCH_KEYS, columns="method")
    assert wide["elapsed_s"].notna().all().all()
    assert wide["strict_certificate"].notna().all().all()
    return wide


def paired_values(frame: pd.DataFrame, comparator: str, candidate: str):
    wide = matched_frame(frame)
    common = wide.strict_certificate[candidate] & wide.strict_certificate[comparator]
    return wide, (wide.elapsed_s[candidate] / wide.elapsed_s[comparator])[common]


def audit_primary(root: Path, frame: pd.DataFrame) -> None:
    manifest = pd.read_csv(root / MANIFEST)
    assert set(manifest.paths) == set(frame.paths) == {800}
    assert len(manifest) == len(set(manifest[WINDOW_KEYS].itertuples(index=False, name=None))) == 92
    assert frame.origin.str[:10].nunique() == 23
    assert set(frame[WINDOW_KEYS].itertuples(index=False, name=None)) == set(
        manifest[WINDOW_KEYS].itertuples(index=False, name=None)
    )
    assert set(frame.method) == {
        CONTROL, FIXED, ADAPTIVE, "early_dual_soc_chain", *EXTENSIVE_ARMS,
    }
    assert len(matched_frame(frame)) == 92 * 4
    assert frame.groupby(["budget_s", "repeat", "method"]).size().eq(92).all()
    assert np.isfinite(frame[["cutoff_upper", "end_upper", "elapsed_s"]]).all().all()
    assert (frame["release_s"] <= frame["budget_s"]).all()
    assert frame.finished_by_cutoff.eq(frame.elapsed_s.le(frame.budget_s)).all()
    assert (~frame.strict_certificate | frame.finished_by_cutoff).all()
    assert frame.better_than_idle.eq(frame.cutoff_upper.lt(frame.idle_score - 1e-7)).all()
    assert (frame.cutoff_lower <= frame.cutoff_upper + 1e-4).all()
    assert (
        frame.loc[frame.strict_certificate, "cutoff_upper"]
        - frame.loc[frame.strict_certificate, "cutoff_lower"]
        <= np.maximum(.002, 1e-4 * frame.loc[frame.strict_certificate, "cutoff_upper"].abs()) + 3e-6 + 1e-7
    ).all()


def availability(group: pd.DataFrame, prefix: str) -> dict:
    lower, upper = (group[f"{prefix}_{side}"] for side in ("lower", "upper"))
    finite = np.isfinite(lower) & np.isfinite(upper)
    gap = 100 * (upper[finite] - lower[finite]) / np.maximum(1., abs(upper[finite]))
    return {
        f"{prefix}_finite_lower": int(finite.sum()),
        f"{prefix}_median_finite_gap_pct": gap.median() if finite.any() else np.nan,
        f"{prefix}_p90_finite_gap_pct": gap.quantile(.9) if finite.any() else np.nan,
    }


def deadline_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (budget, repeat, method), arm in frame.groupby(["budget_s", "repeat", "method"], sort=True):
        wall = 1000 * arm.elapsed_s
        late = ~arm.finished_by_cutoff
        rows.append({
            "paths": int(arm.paths.iloc[0]),
            "budget_s": budget,
            "repeat": repeat,
            "arm": method,
            "windows": len(arm),
            "on_time_certified": int(arm.strict_certificate.sum()),
            "returned_late": int(late.sum()),
            "elapsed_p50_ms": wall.median(),
            "elapsed_p90_ms": wall.quantile(.9),
            "elapsed_max_ms": wall.max(),
            "solver_invocation_p50_ms": 1000 * arm.solver_s.median(),
            "non_solver_invocation_p50_ms": 1000 * (arm.elapsed_s - arm.solver_s).median(),
            "single_solver_invocation": int(arm.solver_calls.eq(1).sum()),
            "time_limit_status": int(arm.status.eq("Time limit reached").sum()),
            "late_p50_overrun_ms": (wall[late] - 1000 * budget).median() if late.any() else np.nan,
            "cutoff_incumbent_better_than_idle": int(arm.better_than_idle.sum()),
            "end_incumbent_better_than_idle": int(arm.end_upper.lt(arm.idle_score - 1e-7).sum()),
            **availability(arm, "cutoff"),
            **availability(arm, "end"),
        })
    return pd.DataFrame(rows)


def calendar_sensitivity(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for repeat, group in frame[frame.budget_s.eq(.25)].groupby("repeat", sort=True):
        for method in (FIXED, ADAPTIVE):
            wide, ratios = paired_values(group, CONTROL, method)
            assert len(wide) == 92 and len(ratios) == 91
            issue_days = pd.DatetimeIndex(ratios.index.get_level_values("origin")).normalize()
            for days, offset_days in ((1, 0), (7, 0), (14, 0), (14, 7), (28, 0)):
                block_start = ANCHOR + timedelta(days=offset_days)
                bins = (issue_days - block_start).days // days
                blocks = [cluster.to_numpy() for _, cluster in ratios.groupby(bins)]
                assert all(len(block) > 0 for block in blocks)
                rng = np.random.default_rng(DRAW_SEED)
                draws = rng.integers(len(blocks), size=(DRAWS, len(blocks)))
                medians = [
                    np.median(np.concatenate([blocks[index] for index in draw]))
                    for draw in draws
                ]
                lo, hi = np.quantile(medians, (.025, .975))
                rows.append({
                    "repeat": repeat,
                    "arm": method,
                    "jointly_certified": len(ratios),
                    "median_paired_ratio": ratios.median(),
                    "block_origin": block_start.strftime("%Y-%m-%d"),
                    "days_per_block": days,
                    "occupied_blocks": len(blocks),
                    "p2_5": lo,
                    "p97_5": hi,
                    "draws": DRAWS,
                    "seed": DRAW_SEED,
                })
    return pd.DataFrame(rows)


def summarize_nested(root: Path, primary_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, interaction_rows = [], []
    primary_keys = set(primary_frame[WINDOW_KEYS].itertuples(index=False, name=None))
    for comparison, path, arms in NESTED:
        historical = pd.read_csv(root / path)
        frame = historical[historical.paths.isin((400, 800)) & historical.method.isin(arms)]
        assert set(frame["sample"]) == {"fresh_400", "fresh_800"}
        assert primary_keys.isdisjoint(set(frame[WINDOW_KEYS].itertuples(index=False, name=None)))
        for (budget, repeat), timed in frame.groupby(["budget_s", "repeat"], sort=True):
            comparator, *candidates = arms
            by_path = {
                path_count: matched_frame(group).droplevel(["paths", "budget_s", "repeat"])
                for path_count, group in timed.groupby("paths", sort=True)
            }
            assert by_path.keys() == {400, 800}
            assert by_path[400].index.equals(by_path[800].index)
            assert set(by_path[400].elapsed_s.columns) == set(arms)
            assert set(by_path[800].elapsed_s.columns) == set(arms)
            for candidate in candidates:
                ratio = {}
                for count, wide in by_path.items():
                    common = wide.strict_certificate[candidate] & wide.strict_certificate[comparator]
                    ratio[count] = (wide.elapsed_s[candidate] / wide.elapsed_s[comparator])[common]
                    rows.append({
                        "comparison": comparison,
                        "paths": count,
                        "budget_s": budget,
                        "repeat": repeat,
                        "reference": comparator,
                        "arm": candidate,
                        "site_issue_keys": len(wide),
                        "reference_certified": int(wide.strict_certificate[comparator].sum()),
                        "candidate_certified": int(wide.strict_certificate[candidate].sum()),
                        "jointly_certified": int(common.sum()),
                        "ratio_median": ratio[count].median() if len(ratio[count]) else np.nan,
                    })
                joint_issues = ratio[400].index.intersection(ratio[800].index)
                if len(joint_issues):
                    interaction = ratio[800].loc[joint_issues] / ratio[400].loc[joint_issues]
                    interaction_rows.append({
                        "comparison": comparison,
                        "budget_s": budget,
                        "repeat": repeat,
                        "reference": comparator,
                        "arm": candidate,
                        "common_at_both_sizes": len(interaction),
                        "ratio_400_on_common": ratio[400].loc[joint_issues].median(),
                        "ratio_800_on_common": ratio[800].loc[joint_issues].median(),
                        "ratio_of_ratios_median": interaction.median(),
                    })
    return pd.DataFrame(rows), pd.DataFrame(interaction_rows)


def check_risk(root: Path) -> pd.DataFrame:
    raw = pd.read_csv(root / RISK)
    reported = pd.read_csv(root / RISK_SUMMARY).sort_values(["sample", "policy"]).reset_index(drop=True)
    assert set(raw.paths) == {800}
    assert not raw.duplicated(["sample", "policy", "origin"]).any()
    valid = raw.energy_tail_positive & raw.peak_tail_positive
    assert raw.shared_tail_jaccard.notna().equals(valid)
    for overlap in raw.loc[valid, "shared_tail_jaccard"]:
        # Both supports have 40 entries, so J = intersection / (80 - intersection).
        intersection = overlap * 80 / (1 + overlap)
        assert np.isclose(intersection, np.round(intersection), rtol=0, atol=1e-10)
    observed = raw.groupby(["sample", "policy"], as_index=False).agg(
        windows=("origin", "size"),
        median_both_tail_jaccard=("shared_tail_jaccard", "median"),
        energy_tail_cases=("energy_tail_positive", "sum"),
        peak_tail_cases=("peak_tail_positive", "sum"),
        both_tail_windows=("shared_tail_jaccard", "count"),
    )
    pd.testing.assert_frame_equal(
        observed[reported.columns.intersection(observed.columns)],
        reported[reported.columns.intersection(observed.columns)],
    )
    return observed[observed.policy.eq("dual")]


def main() -> None:
    script = Path(__file__).resolve()
    base_dir = script.parents[2]
    archive = base_dir / "r3/repro_staging"
    default_root = archive if archive.is_dir() else base_dir
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, default=default_root)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source, out = args.archive_root, args.out
    assert source.resolve() != out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    primary = pd.read_csv(source / PRIMARY)
    audit_primary(source, primary)
    deadline = deadline_summary(primary)
    calendar = calendar_sensitivity(primary)
    nested, interaction = summarize_nested(source, primary)
    risk = check_risk(source)
    for name, summary in (
        ("deadline_summary", deadline),
        ("block_sensitivity", calendar),
        ("nested_summary", nested),
        ("nested_matched_effect", interaction),
        ("tail_overlap_counts", risk),
    ):
        summary.to_csv(out / f"{name}.csv", index=False)
    input_files = [PRIMARY, MANIFEST, RISK, RISK_SUMMARY, *(path for _, path, _ in NESTED)]
    metadata = {
        "source_sha256": {path.as_posix(): sha256((source / path).read_bytes()).hexdigest() for path in input_files},
        "source_rows": {path.as_posix(): len(pd.read_csv(source / path)) for path in input_files},
        "relative_gap_pct": "100 * (upper - lower) / max(1, abs(upper)) for finite bound pairs",
        "original_wall_times_reused": True,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print("Verified frozen case matches, timed-arm outputs and risk summaries.")
    print(f"Wrote five derived tables and their source fingerprints to {out}")


if __name__ == "__main__":
    main()
