"""Check raw household-panel results and isolate repeated certification changes."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd


CORE = "condensed_inout"
FIXED = "grouped_dual_soc_chain"
REFIT = "fixed_mode_refit_only"
CONDITIONAL = "conditional_refit_recentered_tail"
MORALES = "morales_explicit_grouped_chain"
ARMS = (CORE, FIXED, REFIT, CONDITIONAL, MORALES)
ISSUE = ["site", "origin", "paths"]
MATCH = ISSUE + ["budget_s", "repeat"]


def validate(raw, fixtures):
    assert set(raw.method) == set(ARMS)
    assert len(raw) == len(fixtures) * 4 * len(ARMS)
    assert not raw.duplicated(MATCH + ["method"]).any()
    assert raw.groupby(MATCH).method.nunique().eq(len(ARMS)).all()
    assert raw.groupby(ISSUE).size().eq(4 * len(ARMS)).all()
    keys = raw[ISSUE].drop_duplicates().sort_values(ISSUE).reset_index(drop=True)
    pd.testing.assert_frame_equal(keys, fixtures[ISSUE].sort_values(ISSUE).reset_index(drop=True))
    tol = np.maximum(.002, 1e-4 * raw.end_upper.abs()) + 3e-6
    tight = (raw.elapsed_s <= raw.budget_s) & (raw.end_upper - raw.end_lower <= tol + 2e-8)
    assert tight.eq(raw.strict_certificate).all()
    g = raw.groupby(MATCH)
    checks = {}
    for phase in ("cutoff", "end"):
        assert np.isfinite(raw[f"{phase}_upper"]).all()
        assert raw[f"{phase}_lower"].notna().all()
        err = (g[f"{phase}_lower"].max() - g[f"{phase}_upper"].min()).clip(lower=0.)
        assert err.max() <= 1e-4
        checks[f"{phase}_largest_cross_arm_inversion"] = float(err.max())
    checks["rows"] = int(len(raw))
    checks["issued_path_count_pairs"] = int(len(fixtures))
    checks["unique_issues"] = int(len(fixtures.drop_duplicates(["site", "origin"])))
    checks["conditional_failures"] = int(raw.conditional_failures.sum())
    assert checks["conditional_failures"] == 0
    return checks


def paired_stats(raw):
    summary = []
    for (site, count, budget, repeat), rows in raw.groupby(["site", "paths", "budget_s", "repeat"]):
        hit = rows.pivot(index="origin", columns="method", values="strict_certificate")
        elapsed = rows.pivot(index="origin", columns="method", values="elapsed_s")
        grouped = rows.set_index(["origin", "method"]).unstack("method")
        cutoff_gap = grouped.cutoff_upper - grouped.cutoff_lower
        tol = np.maximum(.002, 1e-4 * grouped.cutoff_upper.abs()) + 3e-6
        stall = cutoff_gap / tol
        for control, candidate in ((CORE, FIXED), (FIXED, CONDITIONAL), (REFIT, CONDITIONAL),
                                   (MORALES, CONDITIONAL)):
            common = hit[control] & hit[candidate]
            ratio = elapsed.loc[common, candidate] / elapsed.loc[common, control]
            summary.append(dict(
                site=site, paths=count, budget_s=budget, repeat=repeat, control=control, candidate=candidate,
                issued=len(hit), control_hit=int(hit[control].sum()), candidate_hit=int(hit[candidate].sum()),
                gained=int((~hit[control] & hit[candidate]).sum()),
                lost=int((hit[control] & ~hit[candidate]).sum()), joint=int(common.sum()),
                median_paired_time_ratio=ratio.median(),
                p90_control_return_ms=elapsed[control].quantile(.9) * 1000,
                p90_candidate_return_ms=elapsed[candidate].quantile(.9) * 1000,
                median_control_cutoff_gap=stall[control].median(),
                median_candidate_cutoff_gap=stall[candidate].median(),
                conditional_invocations=int(grouped.conditional_attempts[candidate].gt(0).sum()),
                safe_mode_exclusions=int(grouped.mode_fixed[candidate].sum()),
            ))
    return pd.DataFrame(summary)


def repeat_changes(raw):
    target = raw[raw.budget_s.eq(.25)]
    hit = target.pivot(index=ISSUE, columns=["method", "repeat"], values="strict_certificate")
    outcomes = []
    for ref in (FIXED, REFIT, MORALES):
        candidate = hit[CONDITIONAL]
        control = hit[ref]
        gain = candidate & ~control
        loss = control & ~candidate
        for case in hit.index:
            gains, losses = gain.loc[case], loss.loc[case]
            if not (gains.any() or losses.any()):
                continue
            stamp = lambda x: "both" if x.all() else "one" if x.any() else "none"
            outcomes.append(dict(zip(ISSUE, case), reference=ref, gain=stamp(gains), loss=stamp(losses)))
    return pd.DataFrame(outcomes, columns=ISSUE + ["reference", "gain", "loss"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.raw, dtype={"site": str, "origin": str})
    fixtures = pd.read_csv(args.manifest, dtype={"site": str, "origin": str})
    checks = validate(data, fixtures)
    with args.raw.open("rb") as stream:
        checks["raw_sha256"] = file_digest(stream, "sha256").hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    paired_stats(data).to_csv(args.out / "by_household_and_deadline.csv", index=False)
    repeat_changes(data).to_csv(args.out / "matched_repeated_changes.csv", index=False)
    (args.out / "audit.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(checks))


if __name__ == "__main__":
    main()
