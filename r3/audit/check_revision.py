#!/usr/bin/env python3
"""Recompute selected main-paper and supplement values from released logs."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "r2/experiments"
CONTROL = "condensed_inout"
ADAPTIVE = "gap_budget_dual_soc_chain"
COMPACTS = (CONTROL, "early_dual_soc_chain", "grouped_dual_soc_chain", ADAPTIVE)


def rows(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def arms(rows_in, named="method"):
    output = {}
    for row in rows_in:
        key = (row["site"], row["origin"])
        group = output.setdefault(row[named], {})
        assert key not in group, (row[named], key)
        group[key] = row
    return output


def certificates(arm):
    return {key for key, row in arm.items() if row["strict_certificate"] == "True"}


def check_rounded(value, printed, decimals):
    assert math.isclose(round(value, decimals), printed, abs_tol=10 ** (-decimals - 3)), (value, printed)


def paired_elapsed(control, candidate, keys):
    return median(float(candidate[key]["elapsed_s"]) / float(control[key]["elapsed_s"]) for key in keys)


def study_compacts():
    source = rows(STUDY / "ablation/primary.csv")
    output = {}
    expected_times = ((34.1, 32.0, 27.4, 28.6), (34.1, 31.3, 27.5, 27.8))
    expected_ratios = ((1.0, 1.014, 0.882, 0.914), (1.0, 0.962, 0.860, 0.870))
    for budget, repeat, count in ((.125, 1, 91), (.25, 1, 91), (.25, 2, 91), (1.25, 1, 92)):
        panel = arms(row for row in source if row["sample"] == "new_800"
                     and float(row["budget_s"]) == budget and int(row["repeat"]) == repeat)
        common = certificates(panel[CONTROL])
        assert len(common) == count
        assert all(len(panel[name]) == 92 and certificates(panel[name]) == common for name in COMPACTS)
        if budget != .25:
            continue
        statistics = []
        for index, name in enumerate(COMPACTS):
            arm = panel[name]
            tm = 1000 * median(float(arm[key]["elapsed_s"]) for key in common)
            ratio = paired_elapsed(panel[CONTROL], arm, common)
            check_rounded(tm, expected_times[repeat - 1][index], 1)
            check_rounded(ratio, expected_ratios[repeat - 1][index], 3)
            statistics.append({"method": name, "median_ms": tm, "paired_ratio": ratio})
        stops = [row for row in panel[ADAPTIVE].values() if float(row["chain_stopped"]) > 0]
        assert len(stops) == 58 and sum(float(row["chain_upper"]) > 0 for row in stops) == 57
        output[str(repeat)] = statistics
    return output


def study_extensions():
    source = rows(STUDY / "exact/factorial_raw.csv")
    factorial = []
    for repeat, expected, combined in ((1, 0.891, 1.064), (2, 0.902, 1.061)):
        panel = arms(row for row in source if row["sample"] == "new_800"
                     and float(row["budget_s"]) == .25 and int(row["repeat"]) == repeat)
        common = certificates(panel[CONTROL])
        assert len(common) == 91 and all(certificates(arm) == common for arm in panel.values())
        treatment = panel["morales_explicit_adaptive_chain"]
        ratio = paired_elapsed(panel["morales_explicit_control"], treatment, common)
        total = paired_elapsed(panel[CONTROL], treatment, common)
        check_rounded(ratio, expected, 3)
        check_rounded(total, combined, 3)
        factorial.append({"repeat": repeat, "conditional_ratio": ratio, "combined_over_control": total})
    panel = arms(row for row in rows(STUDY / "ablation/ausgrid.csv") if float(row["budget_s"]) == .125)
    integral = certificates(panel["extensive_cd_reachable"])
    lp_first = certificates(panel["extensive_cd_adaptive"])
    adaptive = certificates(panel[ADAPTIVE])
    assert (len(lp_first), len(integral), len(adaptive), len(lp_first & adaptive)) == (48, 40, 35, 35)
    ratio = paired_elapsed(panel["extensive_cd_adaptive"], panel[ADAPTIVE], lp_first & adaptive)
    check_rounded(ratio, 2.710, 3)
    return factorial, ratio


def study_reduction():
    panel = arms(row for row in rows(STUDY / "approx/direct_cutoff.csv")
                 if row["cohort"] == "primary" and int(row["paths"]) == 800 and float(row["budget_s"]) == .25)
    base = panel[ADAPTIVE]
    assert len(base) == 19 and len(certificates(base)) == 18
    assert certificates(base) == certificates(panel[CONTROL])

    def deltas(arm):
        assert arm.keys() == base.keys()
        return [100 * (float(arm[key]["cutoff_upper"]) - float(base[key]["cutoff_upper"]))
                / max(abs(float(base[key]["cutoff_upper"])), 1e-8) for key in base]

    other = {name: deltas(panel[name]) for name in panel if name not in (CONTROL, ADAPTIVE)}
    assert len(other) == 4 and all(value > 0 for delta in other.values() for value in delta)
    check_rounded(median(other["romisch_fast_forward"]), .311, 3)
    check_rounded(median(other["fixed_tail_medoids"]), .607, 3)
    sensitivity = arms((row for row in rows(STUDY / "approx/retention_check.csv")
                        if float(row["budget_s"]) == .25), "variant")
    more = sorted(median(deltas(arm)) for name, arm in sensitivity.items() if name.endswith("k80"))
    assert len(more) == 2
    check_rounded(more[0], .203, 3)
    check_rounded(more[1], .210, 3)
    return {name: median(delta) for name, delta in other.items()}, more


def study_risk_and_timing():
    file = ROOT / "next_round/reviewer/scenarios/results/risk_scope_offline.csv"
    risks = rows(file)
    risk_values = {}
    for policy, target_peak, target_energy in (("energy_only", 1.74, 14.944), ("dual", 1.61, 14.946)):
        panel = [row for row in risks if row["sample"] == "raw_residential6_800" and row["policy"] == policy]
        assert len(panel) == 40
        peak = mean(float(row["peak_cvar"]) for row in panel)
        energy = mean(float(row["energy_cvar"]) for row in panel)
        check_rounded(peak, target_peak, 2)
        check_rounded(energy, target_energy, 3)
        risk_values[policy] = {"peak_cvar_kw": peak, "cumulative_cvar_kwh": energy}
    timing = {row["mode"]: row for row in rows(ROOT / "r3/timing/final/summary.csv")}
    assert len(timing) == 3
    for mode, expected in (("stock", 9.41), ("wall_interrupt", 6.97), ("fresh_mip", 5.14)):
        row = timing[mode]
        assert row["windows"] == "3" and row["returned_by_5_s"] == row["certified_by_5_s"] == "0"
        check_rounded(float(row["wall_median_s"]), expected, 2)
        check_rounded(float(row["archived_wall_median_s"]), 9.90, 2)
    return risk_values, {mode: float(row["wall_median_s"]) for mode, row in timing.items()}


if __name__ == "__main__":
    factorial, ausgrid_ratio = study_extensions()
    reduction, increased_representatives = study_reduction()
    risks, phases = study_risk_and_timing()
    print(json.dumps({
        "archive_results_checked": True,
        "main_compact_comparison": study_compacts(),
        "storage_cut_factorial": factorial,
        "ausgrid_adaptive_over_lp_first": ausgrid_ratio,
        "reduction_increase_pct": reduction,
        "80_rep_increase_pct": increased_representatives,
        "cossmic6_risk_comparison": risks,
        "phase_diagnostic_return_medians_s": phases,
    }, indent=2))
