"""Replay the archived compact solvers for untimed mechanism diagnostics."""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from unittest.mock import patch

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BACKSTOP_SECONDS = 30.
BIN_KW = .5


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(archive, out):
    sources = {
        "scan": "next_round/kernel/path_scan.cpp",
        "coordinate": "next_round/reviewer/coords/support_rows.cpp",
        "chain": "next_round/reviewer/method/soc_relaxation_adaptive.cpp",
    }
    binaries = {name: out / ("lib_" + name + ".so") for name in sources}
    for name, source in sources.items():
        subprocess.run(
            [os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off",
             "-fPIC", "-shared", str(archive / source), "-o", str(binaries[name])],
            check=True,
        )
    return binaries, {source: digest(archive / source) for source in sources.values()}


def instrument(original):
    source = textwrap.dedent(inspect.getsource(original))
    edits = (
        (
            "bound, rates = recovery.evaluate_chain(np.asarray(solution.row_dual))",
            "dual = np.asarray(solution.row_dual)\n"
            "        bound, rates = recovery.evaluate_chain(dual)",
        ),
        (
            "return max(lower, bound), new_best, new_upper",
            "self.observe_chain(window, risk, dual, calls, upper, lower, new_upper, bound)\n"
            "        return max(lower, bound), new_best, new_upper",
        ),
        (
            "    exact_benders.verify_interval(lower, upper)",
            "    self.raw_bracket = (upper, lower)\n"
            "    exact_benders.verify_interval(lower, upper)",
        ),
    )
    for expected, replacement in edits:
        if source.count(expected) != 1:
            raise RuntimeError("Archived solver differs from the expected instrumentation anchors.")
        source = source.replace(expected, replacement)
    namespace = dict(original.__globals__)
    exec(compile(source, "<instrumented archived BatterySolver.__call__>", "exec"), namespace)
    return namespace["__call__"]


class KernelOutput:
    """Capture the native objective before the Python wrapper subtracts a guard."""
    def __init__(self, kernel):
        self.kernel = kernel
        self.objective = None

    def __call__(self, *args):
        status = self.kernel(*args)
        if status == 0:
            self.objective = ctypes.cast(args[-2], ctypes.POINTER(ctypes.c_double))[0]
        return status


def weighted_bins(knots, weights, power):
    keep = (knots > -power) & (knots < power) & (weights > 0.)
    knots, weights = knots[keep], weights[keep]
    n_bins = int(np.ceil(2. * power / BIN_KW))
    indices = np.minimum(n_bins - 1, ((knots + power) / BIN_KW).astype(int))
    totals = np.bincount(indices, weights=weights, minlength=n_bins)
    counts = np.bincount(indices, minlength=n_bins)
    low = np.full(n_bins, np.inf)
    high = np.full(n_bins, -np.inf)
    np.minimum.at(low, indices, knots)
    np.maximum.at(high, indices, knots)
    occupied = counts > 0
    guards = np.zeros(n_bins)
    guards[occupied] = totals[occupied] * (high[occupied] - low[occupied]) / 4.
    return indices, knots, weights, totals, counts, guards


def split_stage(knots, weights, delta):
    order = np.argsort(knots, kind="stable")
    knots, weights = knots[order], weights[order]
    count, bound, begin = 0, 0., 0
    while begin < len(knots):
        end = begin + 1
        total = weights[begin]
        while end < len(knots):
            new_total = total + weights[end]
            if new_total * (knots[end] - knots[begin]) / 4. > delta:
                break
            total = new_total
            end += 1
        bound = max(bound, total * (knots[end - 1] - knots[begin]) / 4.)
        begin, count = end, count + 1
    return bound, count


def compression_guards(window, risk, dual, allowance_per_stage, cfg):
    energy, peak = risk.mixture(dual)
    scale = cfg.DT * (window.prices - cfg.EXPORT_PRICE + cfg.EXPECTED_LOSS_WEIGHT)
    export = scale[:, None] * risk.mass + cfg.DT * energy + peak.T
    imported = cfg.DT * (cfg.EXPECTED_LOSS_WEIGHT * risk.mass + energy)
    fixed_sum, adaptive_sum, split_bins = 0., 0., 0
    for time, net in enumerate(risk.net.T):
        indices, knots, weights, totals, counts, guards = weighted_bins(
            np.column_stack((-net, window.limit - net)).ravel(),
            np.column_stack((export[time], imported)).ravel(),
            cfg.POWER,
        )
        fixed_sum += np.max(guards)
        for index in np.flatnonzero((totals * BIN_KW / 4. > allowance_per_stage) & (counts >= 2)):
            members = indices == index
            guards[index], groups = split_stage(knots[members], weights[members], allowance_per_stage)
            split_bins += int(groups > 1)
        adaptive_sum += np.max(guards)
    return fixed_sum, adaptive_sum, split_bins


def closure(upper_before, lower_before, upper_after, lower_after, cfg):
    def passes(upper, lower):
        return upper - lower <= max(cfg.ABS_TOL, cfg.REL_TOL * abs(upper)) + cfg.NUM_TOL

    if passes(upper_before, lower_before):
        raise AssertionError("Expected a nonclosed pre-call gap.")
    lower_passes = passes(upper_before, lower_after)
    upper_passes = passes(upper_after, lower_before)
    both_pass = passes(upper_after, lower_after)
    if lower_passes and upper_passes:
        return "either"
    if lower_passes:
        assert both_pass
        return "lower_only"
    if upper_passes:
        assert both_pass
        return "upper_only"
    return "joint_only" if both_pass else "open"


def probe(window, risk, dual, upper_before, kernels, convex, cfg):
    hooks = tuple(KernelOutput(k) for k in kernels)
    allowance = .2 * max(cfg.ABS_TOL, cfg.REL_TOL * abs(upper_before))
    stage = allowance / window.h
    full, _ = convex.SocChain(window, risk, hooks, explicit=True).evaluate_chain(dual)
    fixed, _ = convex.GroupedSocChain(window, risk, hooks, explicit=True).evaluate_chain(dual)
    adaptive, _ = convex.GroupedSocChain(window, risk, hooks, explicit=True, stage_error=stage).evaluate_chain(dual)
    raw_full, raw_fixed, raw_adaptive = (hook.objective for hook in hooks)
    fixed_guard, adaptive_guard, split_bins = compression_guards(window, risk, dual, stage, cfg)
    fixed_loss, adaptive_loss = raw_full - raw_fixed, raw_full - raw_adaptive
    rounding = 2e-8
    assert -rounding <= fixed_loss <= fixed_guard + rounding, (fixed_loss, fixed_guard)
    assert -rounding <= adaptive_loss <= adaptive_guard + rounding, (adaptive_loss, adaptive_guard)
    assert adaptive_guard <= allowance + rounding
    assert raw_adaptive + rounding >= raw_fixed
    return {
        "unguarded_full_minus_fixed": fixed_loss,
        "unguarded_full_minus_adaptive": adaptive_loss,
        "fixed_compression_guard": fixed_guard,
        "adaptive_compression_guard": adaptive_guard,
        "adaptive_allowance": allowance,
        "split_stage_bins": split_bins,
        "full_lower_after_roundoff_guard": full,
        "fixed_lower_after_roundoff_guard": fixed,
        "adaptive_lower_after_roundoff_guard": adaptive,
    }


def fixtures(replay, study, smoke):
    frozen = pd.read_csv(study / "primary_windows.csv")
    series = {site: replay.complete_series(site) for site in frozen.site.unique()}
    windows, identity = [], []
    for spec in frozen.head(smoke or len(frozen)).itertuples(index=False):
        stamp = pd.Timestamp(spec.origin)
        slot = stamp.hour * 2 + stamp.minute // 30
        _, _, paths, stamps, position = replay.choose_paths(series[spec.site], stamp.strftime("%Y-%m-%d"), slot)
        assert series[spec.site].index[position] == stamp
        case = (spec.site, spec.origin, paths, stamps, spec.import_reference)
        windows.append((spec.sample, spec.panel, case))
        identity.append(dict(
            sample=spec.sample, panel=spec.panel, site=spec.site, origin=spec.origin,
            paths=len(paths), horizon=paths.shape[1], import_reference=spec.import_reference,
            path_digest=hashlib.sha256(np.ascontiguousarray(paths).tobytes()).hexdigest(),
            time_digest=hashlib.sha256(np.ascontiguousarray(stamps, dtype="datetime64[ns]").tobytes()).hexdigest(),
        ))
    observed = pd.DataFrame(identity)
    pd.testing.assert_frame_equal(observed, frozen.head(len(windows)), check_dtype=False)
    return windows, observed


def compare_to_frozen(solved, study):
    original = pd.read_csv(study / "primary.csv", low_memory=False)
    original = original.loc[original.budget_s.eq(.25) & original.strict_certificate].copy()
    original = original.merge(solved, on=["site", "origin", "method"], validate="many_to_one")
    columns = ("chain_attempts", "chain_stopped", "solver_calls", "end_upper", "end_lower")
    gaps = {}
    for column in columns:
        gaps[column] = np.abs(original[column + "_x"] - original[column + "_y"]).max().item()
    assert len(original) > 0
    assert all(gaps[item] == 0 for item in columns[:3]), gaps
    assert all(gaps[item] <= 1e-7 for item in columns[3:]), gaps
    return {"matched_certified_archive_arm_rows": len(original), "max_absolute_difference": gaps}


def summarize(calls, solves, report):
    by_method = {}
    for arm, group in calls.groupby("method"):
        closed = group.loc[group.closure.ne("open")]
        by_method[arm] = {
            "diagnostic_calls": len(group),
            "closing_calls": len(closed),
            "closure_counts": closed.closure.value_counts().to_dict(),
        }
    aligned = calls.loc[calls.method.eq("gap_budget_dual_soc_chain")]
    contrasts = {
        "adaptive_arm_call_snapshots": len(aligned),
        "fixed_guard_exceeds_adaptive_allowance": int(
            (aligned.fixed_compression_guard > aligned.adaptive_allowance + 2e-8).sum()),
        "fixed_observed_loss_exceeds_adaptive_allowance": int(
            (aligned.unguarded_full_minus_fixed > aligned.adaptive_allowance + 2e-8).sum()),
        "adaptive_snapshots_requiring_split": int(aligned.split_stage_bins.gt(0).sum()),
        "same_snapshot_guards": {
            mode: {
                "loss_median": aligned[f"unguarded_full_minus_{mode}"].median().item(),
                "loss_max": aligned[f"unguarded_full_minus_{mode}"].max().item(),
                "guard_median": aligned[f"{mode}_compression_guard"].median().item(),
                "guard_max": aligned[f"{mode}_compression_guard"].max().item(),
            } for mode in ("fixed", "adaptive")
        },
    }
    report.update({"closure_by_method": by_method, "same_snapshot_compression": contrasts,
                   "raw_final_inversions_gt_zero": int(solves.raw_lower.gt(solves.raw_upper).sum()),
                   "raw_final_max_inversion": max(0., (solves.raw_lower - solves.raw_upper).max().item())})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Extracted R3 reproduction package.")
    parser.add_argument("--out", type=Path, required=True, help="New directory for diagnostic evidence.")
    parser.add_argument("--smoke", type=int)
    options = parser.parse_args()
    archive, out = options.archive.resolve(), options.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        parser.error("Use an empty output directory.")
    study = archive / "r2/experiments/ablation"
    sys.path[:0] = [str(archive / "next_round/reviewer/method"), str(HERE.parent / "numerical")]
    import run_chain as chain
    from audit_certificates import plan_residuals
    from scenario_scale import physical_score
    import convex_chain as convex
    import lagrange as cfg
    import highspy

    windows, manifest = fixtures(chain.replay, study, options.smoke)
    binaries, source_hashes = build(archive, out)
    coordinate = chain.coordinate
    coordinate.TRANSFORM = coordinate.load_transform(binaries["coordinate"])
    coordinate.common.SCAN = coordinate.common.load_library(binaries["scan"])
    chain.CHAIN_KERNEL = convex.load_chain(binaries["chain"])
    traced = instrument(cfg.BatterySolver.__call__)
    arms = (cfg.BASELINE, cfg.CHAIN_EARLY, cfg.CHAIN_GROUPED, cfg.CHAIN_ADAPTIVE)

    calls, solves, plans = [], [], []
    with patch.object(cfg.BatterySolver, "__call__", traced):
        for index, (_, _, (site, origin, paths, timestamps, limit)) in enumerate(windows):
            window = coordinate.Window.make(paths, timestamps, chain.replay.INITIAL,
                                            chain.replay.CAPACITY, limit)
            for method in arms:
                call_start = len(calls)
                with chain.settings(method, window.h) as solver:
                    def observe(current, risk, dual, solver_calls, upper0, lower0, upper1, chain_lower):
                        lower1 = max(lower0, chain_lower)
                        record = dict(
                            site=site, origin=origin, method=method,
                            chain_call=len(calls) - call_start + 1, master_solves=solver_calls,
                            dual_sha256=hashlib.sha256(np.ascontiguousarray(dual).tobytes()).hexdigest(),
                            upper_pre=upper0, lower_pre=lower0, upper_post=upper1, lower_post=lower1,
                            chain_lower=chain_lower,
                            closure=closure(upper0, lower0, upper1, lower1, cfg),
                        )
                        details = probe(current, risk, dual, upper0, chain.CHAIN_KERNEL, convex, cfg)
                        lookup = {
                            cfg.CHAIN_EARLY: "full", cfg.CHAIN_GROUPED: "fixed", cfg.CHAIN_ADAPTIVE: "adaptive",
                        }
                        assert abs(chain_lower - details[lookup[method] + "_lower_after_roundoff_guard"]) <= 1e-8
                        calls.append(record | details)

                    solver.observe_chain = observe
                    result = solver(window, budget=BACKSTOP_SECONDS, method=method)
                score = physical_score(window, result.plan)
                assert abs(score - result.objective) <= 8e-8
                assert result.tight and result.elapsed < BACKSTOP_SECONDS
                raw_upper, raw_lower = solver.raw_bracket
                call_records = calls[call_start:]
                closing_calls = sum(item["closure"] != "open" for item in call_records)
                assert len(call_records) == solver.data["chain_attempts"]
                assert closing_calls == solver.data["chain_stopped"]
                solves.append(dict(
                    site=site, origin=origin, method=method, raw_upper=raw_upper, raw_lower=raw_lower,
                    end_upper=result.objective, end_lower=result.bound, audited_gap_pass_at_return=result.tight,
                    solver_calls=result.calls, chain_attempts=len(call_records), chain_stopped=closing_calls,
                    initial_kwh=window.initial, capacity_kwh=window.capacity, independent_score=score,
                    **plan_residuals(result.plan, window.initial, window.capacity,
                                    power=cfg.POWER, eta=cfg.ETA, dt=cfg.DT),
                ))
                plans.append(result.plan.copy())
            if (index + 1) % 8 == 0:
                print(f"{index+1}/{len(windows)} windows complete", flush=True)

    traces = pd.DataFrame(calls)
    final = pd.DataFrame(solves)
    report = {
        "purpose": "Untimed replay for bound attribution and numerical diagnostics; no elapsed times used.",
        "backend": highspy.Highs().version(),
        "backstop_seconds": BACKSTOP_SECONDS,
        "fixture_rows": len(windows),
        "compact_solve_rows": len(final),
        "source_sha256": source_hashes | {
            "next_round/reviewer/method/lagrange.py": digest(archive / "next_round/reviewer/method/lagrange.py"),
            "next_round/reviewer/method/convex_chain.py": digest(
                archive / "next_round/reviewer/method/convex_chain.py"
            ),
            "r2/experiments/ablation/primary_windows.csv": digest(study / "primary_windows.csv"),
            "r2/experiments/ablation/primary.csv": digest(study / "primary.csv"),
        },
        "archive_250ms_consistency": compare_to_frozen(final, study),
    }
    manifest.to_csv(out / "trace_windows.csv", index=False)
    traces.to_csv(out / "trace_calls.csv", index=False)
    final.to_csv(out / "trace_solves.csv", index=False)
    np.savez_compressed(out / "trace_plans.npz", plans=np.stack(plans))
    report = summarize(traces, final, report)
    (out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
