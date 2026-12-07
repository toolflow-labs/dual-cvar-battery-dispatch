"""Independent decoder and stopping checks for the frozen numerical results."""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


POWER = 100.0
ETA = .95
DT = .5
TOL = 2e-5
BRACKET_TOL = 1e-4
COMPACT = {
    "condensed_inout", "early_dual_soc_chain", "grouped_dual_soc_chain",
    "gap_budget_dual_soc_chain",
}


def plan_residuals(plan, initial, capacity, *, power=POWER, eta=ETA, dt=DT):
    """Return separate nonnegative power, energy and exclusivity residuals."""
    plan = np.asarray(plan, dtype=np.float64)
    if plan.ndim != 2 or plan.shape[1] != 3 or not len(plan) or not np.isfinite(plan).all():
        raise ValueError("Expected a finite (charge, discharge, energy) array")
    charge, discharge, energy = plan.T
    increments = dt * (eta * charge - discharge / eta)
    previous = np.r_[initial, energy[:-1]]
    return {
        "power_upper_violation_kw": float(max(0., max(charge.max(), discharge.max()) - power)),
        "power_lower_violation_kw": float(max(0., -min(charge.min(), discharge.min()))),
        "simultaneous_power_kw": float(max(0., np.minimum(charge, discharge).max())),
        "soc_bound_violation_kwh": float(max(0., .1 * capacity - energy.min(),
                                             energy.max() - .9 * capacity)),
        "energy_balance_residual_kwh": float(np.abs((energy - previous) - increments).max()),
        "soc_reconstruction_residual_kwh": float(np.abs((initial + np.cumsum(increments)) - energy).max()),
    }


def exact_soc_violation(plan, initial, capacity):
    """Audit actions represented as binary floats against rational model constants."""
    energy = Fraction(float(initial))
    capacity = Fraction(float(capacity))
    low, high = capacity / 10, 9 * capacity / 10
    eta = Fraction(19, 20)
    violation = Fraction(0)
    for charge, discharge, _ in plan:
        energy += (eta * Fraction(float(charge)) - Fraction(float(discharge)) / eta) / 2
        violation = max(violation, low - energy, energy - high)
    return float(violation)


def gap_tolerance(upper):
    return max(.002, 1e-4 * abs(upper)) + 3e-6


def audit_interval(rows, source, group_fields):
    """Check persisted brackets and verify reported strict flags independently."""
    result = {
        "rows": len(rows), "certified": 0,
        "end_finite": 0, "cutoff_finite": 0,
        "end_L_gt_U": 0, "cutoff_L_gt_U": 0,
        "end_max_positive_L_minus_U": 0., "cutoff_max_positive_L_minus_U": 0.,
        "certified_max_positive_cutoff_gap_minus_tolerance": 0.,
    }
    groups = {}
    by_method = {}
    unique = set()
    for row in rows:
        key = tuple(row[field] for field in group_fields)
        method_key = key + (row.get("variant", row["method"]),)
        if method_key in unique:
            raise AssertionError((source, "duplicate arm", method_key))
        unique.add(method_key)
        group = groups.setdefault(key, [-np.inf, np.inf, -np.inf, np.inf])
        method = by_method.setdefault(method_key[-1], {
            "rows": 0, "end_L_gt_U": 0, "cutoff_L_gt_U": 0,
        })
        method["rows"] += 1
        for index, prefix in enumerate(("end", "cutoff")):
            upper = float(row[f"{prefix}_upper"])
            lower = float(row[f"{prefix}_lower"])
            if not np.isfinite(upper) or np.isnan(lower):
                raise AssertionError((source, method_key, prefix, upper, lower))
            if np.isfinite(lower):
                result[f"{prefix}_finite"] += 1
            discrepancy = lower - upper
            if discrepancy > BRACKET_TOL:
                raise AssertionError((source, method_key, prefix, discrepancy))
            result[f"{prefix}_L_gt_U"] += int(discrepancy > 0)
            method[f"{prefix}_L_gt_U"] += int(discrepancy > 0)
            field = f"{prefix}_max_positive_L_minus_U"
            result[field] = max(result[field], discrepancy)
            group[2 * index] = max(group[2 * index], lower)
            group[2 * index + 1] = min(group[2 * index + 1], upper)
        elapsed, budget = float(row["elapsed_s"]), float(row["budget_s"])
        upper, lower = float(row["end_upper"]), float(row["end_lower"])
        recomputed = elapsed <= budget and np.isfinite(lower) and upper - lower <= gap_tolerance(upper)
        reported = row["strict_certificate"] == "True"
        if reported != recomputed:
            raise AssertionError((source, method_key, "on-time flag mismatch", recomputed, reported))
        if reported:
            result["certified"] += 1
            for prefix in ("end", "cutoff"):
                upper = float(row[f"{prefix}_upper"])
                lower = float(row[f"{prefix}_lower"])
                excess = upper - lower - gap_tolerance(upper)
                if excess > 2e-8:
                    raise AssertionError((source, method_key, prefix, excess))
                if prefix == "cutoff":
                    field = "certified_max_positive_cutoff_gap_minus_tolerance"
                    result[field] = max(result[field], excess)
    result["matched_groups"] = len(groups)
    result["by_method"] = by_method
    result["cross_arm_end_max_positive_L_minus_U"] = max(
        0., *(lower - upper for lower, upper, _, _ in groups.values())
    )
    result["cross_arm_cutoff_max_positive_L_minus_U"] = max(
        0., *(lower - upper for _, _, lower, upper in groups.values())
    )
    assert result["cross_arm_end_max_positive_L_minus_U"] <= BRACKET_TOL, source
    assert result["cross_arm_cutoff_max_positive_L_minus_U"] <= BRACKET_TOL, source
    return result


def read_csv(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def audit_archived_plans(plan_sources, output):
    """Check every current archived cutoff action array without solver calls."""
    detail = []
    for source, rows in plan_sources.items():
        for row in rows:
            plan = np.asarray(json.loads(row["cutoff_plan"]), dtype=float)
            identity = [source, row.get("cohort", "primary"), row["site"], row["origin"],
                        row["paths"], row["budget_s"], row["method"],
                        row.get("variant", row["method"]), row["strict_certificate"]]
            values = plan_residuals(plan, initial=100., capacity=200.)
            admits = (values["power_upper_violation_kw"] <= TOL
                      and values["soc_bound_violation_kwh"] <= TOL)
            physical_check = (values["power_lower_violation_kw"] <= 2e-6
                              and values["soc_reconstruction_residual_kwh"] <= 2e-6
                              and values["simultaneous_power_kw"] <= 1e-7)
            if not admits or not physical_check:
                raise AssertionError((identity, values))
            values["exact_action_soc_bound_violation_kwh"] = exact_soc_violation(plan, 100., 200.)
            detail.append(dict(zip(
                ("archive", "cohort", "site", "origin", "paths", "budget_s",
                 "method", "variant", "strict_certificate"), identity, strict=True), **values))
    if output:
        with gzip.open(output, "wt", newline="") as dst:
            writer = csv.DictWriter(dst, fieldnames=tuple(detail[0]))
            writer.writeheader()
            writer.writerows(detail)
    sets = {
        "all": detail,
        "archived_exact_compact_arms": [row for row in detail if row["method"] in COMPACT],
        "archived_on_time_certificates": [row for row in detail if row["strict_certificate"] == "True"],
    }
    results = {}
    fields = tuple(values)
    for name, selected in sets.items():
        results[name] = {
            "rows": len(selected),
            "max_residuals": {field: max(row[field] for row in selected) for field in fields},
            "positive_residual_counts": {
                field: sum(row[field] > 0 for row in selected) for field in fields
            },
        }
    return results


def audit(release, output_dir):
    experiments = release / "r2" / "experiments"
    frozen = {
        "primary": experiments / "ablation/primary.csv",
        "ausgrid": experiments / "ablation/ausgrid.csv",
        "stress": experiments / "ablation/stress.csv",
        "factorial": experiments / "exact/factorial_raw.csv",
        "direct_cutoff": experiments / "approx/direct_cutoff.csv",
        "retention_check": experiments / "approx/retention_check.csv",
    }
    archived = {name: read_csv(path) for name, path in frozen.items()}
    suite = {}
    for name, rows in archived.items():
        keys = ["site", "origin", "paths", "budget_s"]
        keys += [field for field in ("cohort", "sample", "repeat") if field in rows[0]]
        suite[name] = audit_interval(rows, frozen[name].name, keys)
    exact = [row for row in archived["primary"] if row["method"] in COMPACT]
    suite["primary_compact"] = audit_interval(
        exact, "primary compact", ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    )
    exact_250 = [row for row in exact if float(row["budget_s"]) == .25]
    suite["primary_compact_at_250ms"] = audit_interval(
        exact_250, "primary compact at 250 ms", ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    )
    return {
        "source_sha256": {name: sha256(path.read_bytes()).hexdigest() for name, path in frozen.items()},
        "stored_brackets": suite,
        "retained_cutoff_actions": audit_archived_plans(
            {name: archived[name] for name in ("direct_cutoff", "retention_check")},
            output_dir / "archived_plan_residuals.csv.gz" if output_dir else None,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path, help="R3 reproduction package root")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
    result = json.dumps(audit(args.release, args.output), indent=2) + "\n"
    if args.output:
        (args.output / "numerical_audit.json").write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
