"""Audit the replay evidence independently of the solver wrapper."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ADAPTIVE = "gap_budget_dual_soc_chain"
FIXED = "grouped_dual_soc_chain"
UNCOMPRESSED = "early_dual_soc_chain"
CONTROL = "condensed_inout"
KEYS = ["site", "origin", "method"]
TRACE_EPS = 2e-8


def numeric_pass(upper, lower):
    """Evaluate the paper's numerical gap test at the specified pair."""
    return upper - lower <= np.maximum(0.002, 1e-4 * upper.abs()) + 3e-6


def verify(archive, evidence, expected_windows):
    source_document = json.loads((evidence / "summary.json").read_text())
    for relative, expected_hash in source_document["source_sha256"].items():
        assert hashlib.sha256((archive / relative).read_bytes()).hexdigest() == expected_hash, relative

    calls = pd.read_csv(evidence / "trace_calls.csv", float_precision="round_trip")
    solves = pd.read_csv(evidence / "trace_solves.csv", float_precision="round_trip")
    windows = pd.read_csv(evidence / "trace_windows.csv", float_precision="round_trip")
    study = archive / "r2/experiments/ablation"
    archived_windows = pd.read_csv(study / "primary_windows.csv", float_precision="round_trip")
    pd.testing.assert_frame_equal(windows, archived_windows.head(expected_windows))
    assert len(solves) == 4 * len(windows) == 4 * expected_windows
    assert not solves.duplicated(KEYS).any()
    assert set(solves.method.unique()) == {CONTROL, UNCOMPRESSED, FIXED, ADAPTIVE}
    assert solves.groupby(KEYS[:2]).method.nunique().eq(4).all()
    assert set(zip(solves.site, solves.origin)) == set(zip(windows.site, windows.origin))
    with np.load(evidence / "trace_plans.npz", allow_pickle=False) as data:
        assert data["plans"].shape == (len(solves), windows.horizon.iloc[0], 3)
        assert np.isfinite(data["plans"]).all()

    np.testing.assert_array_equal(solves.end_upper, solves.raw_upper)
    np.testing.assert_allclose(solves.end_upper, solves.independent_score, rtol=0, atol=8e-8)
    np.testing.assert_array_equal(solves.end_lower, np.minimum(solves.raw_lower, solves.raw_upper))
    assert solves.raw_lower.le(solves.raw_upper + 1e-4).all()
    assert numeric_pass(solves.end_upper, solves.end_lower).all()

    assert not calls.duplicated(KEYS + ["chain_call"]).any()
    assert calls.dual_sha256.str.fullmatch(r"[a-f0-9]{64}").all()
    assert calls.upper_post.le(calls.upper_pre).all()
    np.testing.assert_array_equal(calls.lower_post, np.maximum(calls.lower_pre, calls.chain_lower))
    assert not numeric_pass(calls.upper_pre, calls.lower_pre).any()
    low = numeric_pass(calls.upper_pre, calls.lower_post)
    up = numeric_pass(calls.upper_post, calls.lower_pre)
    combined = numeric_pass(calls.upper_post, calls.lower_post)
    classification = np.select((low & up, low, up, combined), ("either", "lower_only", "upper_only", "joint_only"),
                               default="open")
    np.testing.assert_array_equal(calls.closure, classification)
    counted = calls.assign(closes=combined.astype(int)).groupby(KEYS).agg(
        independently_counted_attempts=("closes", "size"), independently_counted_stops=("closes", "sum")
    )
    merged = solves.merge(counted, on=KEYS, how="left", validate="one_to_one").fillna({
        "independently_counted_attempts": 0, "independently_counted_stops": 0
    })
    np.testing.assert_array_equal(merged.chain_attempts, merged.independently_counted_attempts)
    np.testing.assert_array_equal(merged.chain_stopped, merged.independently_counted_stops)
    assert merged.chain_stopped.isin((0, 1)).all()

    for mode in ("fixed", "adaptive"):
        loss = calls[f"unguarded_full_minus_{mode}"]
        guard = calls[f"{mode}_compression_guard"]
        assert (loss >= -TRACE_EPS).all()
        assert (loss <= guard + TRACE_EPS).all()
    assert (calls.adaptive_compression_guard <= calls.adaptive_allowance + TRACE_EPS).all()

    archived = pd.read_csv(study / "primary.csv", low_memory=False)
    pair = archived.loc[archived.budget_s.eq(.25) & archived.strict_certificate].merge(
        solves, on=KEYS, validate="many_to_one"
    )
    assert len(pair) == source_document["archive_250ms_consistency"]["matched_certified_archive_arm_rows"]
    if expected_windows == len(archived_windows):
        assert len(pair) == 728
    for column in ("solver_calls", "chain_attempts", "chain_stopped"):
        np.testing.assert_array_equal(pair[column + "_x"], pair[column + "_y"])
    for column in ("end_upper", "end_lower"):
        np.testing.assert_allclose(pair[column + "_x"], pair[column + "_y"], rtol=0., atol=1e-7)

    adaptive_calls = calls.loc[calls.method.eq(ADAPTIVE)]
    closing = adaptive_calls.loc[adaptive_calls.closure.ne("open")]
    fixed_substitute = numeric_pass(
        closing.upper_post, np.maximum(closing.lower_pre, closing.fixed_lower_after_roundoff_guard)
    )
    closures = calls.groupby("method").closure.value_counts().unstack(fill_value=0)
    return {
        "windows": len(windows),
        "arm_replays": len(solves),
        "call_snapshots": len(calls),
        "matched_timed_archival_arm_rows": len(pair),
        "max_archival_upper_difference": (pair.end_upper_x - pair.end_upper_y).abs().max().item(),
        "max_archival_lower_difference": (pair.end_lower_x - pair.end_lower_y).abs().max().item(),
        "closures": closures.to_dict(orient="index"),
        "adaptive_closing_calls": len(closing),
        "adaptive_closing_calls_that_pass_with_fixed_l_and_same_post_u": int(fixed_substitute.sum()),
        "call_bracket_inversions_before": int(calls.lower_pre.gt(calls.upper_pre).sum()),
        "call_bracket_inversions_after": int(calls.lower_post.gt(calls.upper_post).sum()),
        "raw_final_bracket_inversions": int(solves.raw_lower.gt(solves.raw_upper).sum()),
        "maximum_violations_in_solver_units": {
            name: solves[name].max().item() for name in (
                "power_upper_violation_kw", "power_lower_violation_kw", "simultaneous_power_kw",
                "soc_bound_violation_kwh", "energy_balance_residual_kwh", "soc_reconstruction_residual_kwh",
            )
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--expected-windows", type=int, default=92)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = verify(args.archive, args.evidence, args.expected_windows)
    serialized = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.write_text(serialized)
    print(serialized, end="")


if __name__ == "__main__":
    main()
