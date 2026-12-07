"""Recompute R7 results from archived per-issue records and draw Fig. 2."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIXED = "grouped_dual_soc_chain"
ROLL_FIXED = "explicit_fixed_chain"
REFIT = "fixed_mode_refit_only"
CONDITIONED = "conditional_refit_recentered_tail"
WITHOUT_TAIL_REFRESH = "conditional_with_fixed_mode_refit"
MORALES = "morales_explicit_grouped_chain"
ROLL_KEYS = ["episode", "offset", "origin"]
ISSUE = ["site", "origin"]
STRESS = "r5/audit/pressure_faceoff.csv"
MAIN = "r5/rolling_conditional/cossmic4_rolling_250.csv"
INPUTS = (
    MAIN, STRESS, "r5/conditional/soc_morales.csv", "r5/conditional/primary_final.csv",
    "r5/factorial/results/primary.csv", "r5/factorial/results/small.csv", "r5/backend/fresh.csv",
    "r2/experiments/ablation/primary.csv", "r2/experiments/ablation/primary_windows.csv",
    "r2/experiments/ablation/stress_windows.csv", "r4/attribution/results/trace_calls.csv",
    "r6/households/matched.csv", "r6/households/high_export_matched.csv",
    "r6/model/results_complete.csv", "r6/engine/fresh.csv", "r6/engine/stress.csv",
    "r2/experiments/approx/direct_cutoff.csv", "r2/experiments/approx/retention_check.csv",
    "next_round/reviewer/scenarios/results/risk_scope_offline.csv",
)


def budget(frame, seconds):
    return frame[np.isclose(frame.budget_s, seconds)]


def compare(frame, keys, *, arm="method", cert="strict_certificate",
            base=FIXED, against=CONDITIONED):
    columns = ["site", "origin"] if keys is None else keys
    certificates = frame.pivot(index=columns, columns=arm, values=cert).astype(bool)
    times = frame.pivot(index=columns, columns=arm, values="elapsed_s").astype(float)
    mask = certificates[base] & certificates[against]
    gained = certificates[against] & ~certificates[base]
    lost = ~certificates[against] & certificates[base]
    ratio = times.loc[mask, against] / times.loc[mask, base]
    medians = (1e3 * times.loc[mask].median()).to_dict()
    return (dict(issued=len(certificates), certs=certificates.sum().to_dict(), gains=int(gained.sum()),
                 losses=int(lost.sum()), jointly=int(mask.sum()),
                 ratio=float(ratio.median()) if len(ratio) else None, both_median_ms=medians if len(ratio) else {},
                 p90_ms=(1e3*times.loc[mask].quantile(.90)).to_dict() if len(ratio) else {}),
            certificates, times, gained, lost)


def episode_timing(frame):
    summed = frame.groupby(["episode", "arm"]).elapsed_s.sum().unstack("arm")
    values = summed[CONDITIONED] / summed[ROLL_FIXED]
    dates = values.index.str[:10]
    clusters = [group.to_numpy() for _, group in values.groupby(dates)]
    rng = np.random.default_rng(20261206)
    draws = [np.median(np.concatenate([clusters[j] for j in sample]))
             for sample in rng.integers(len(clusters), size=(3000, len(clusters)))]
    return dict(episodes=len(values), dates=len(clusters), ratio=values.median(),
                date_cluster_interval=np.quantile(draws, [.025, .975]).tolist())


def rolling(frame):
    report = {}
    rescued = None
    for story, panel in frame.groupby("policy"):
        warm = panel[panel.warm_seed]
        assert len(panel) == 234 * 4 and len(warm) == 195 * 4
        all_rows, *_ = compare(panel, ROLL_KEYS, arm="arm", cert="certified", base=ROLL_FIXED)
        partial, flags, times, gain, loss = compare(warm, ROLL_KEYS, arm="arm",
                                                   cert="certified", base=ROLL_FIXED)
        assert len(flags) == flags.index.get_level_values("origin").nunique() == 195
        assert partial["certs"][ROLL_FIXED] == partial["certs"][REFIT] == 157
        assert partial["certs"][CONDITIONED] == (162 if story == "matched" else 163)
        assert not loss.any()
        issued_plans = warm.pivot(index=ROLL_KEYS, columns="arm", values="publication_upper")
        extra = warm[warm.arm.eq(CONDITIONED)].set_index(ROLL_KEYS).loc[gain[gain].index].reset_index()
        partial.update(
            rescued_dates=int(extra.origin.str[:10].nunique()),
            added_stage_stops=int(extra.conditional_stopped.sum()),
            stage_calls=int(warm[warm.arm.eq(CONDITIONED)].conditional_attempts.sum()),
            stage_mode_fixes=int(warm[warm.arm.eq(CONDITIONED)].mode_fixed.sum()),
            median_publication_score_difference=float(
                (issued_plans[CONDITIONED] - issued_plans[ROLL_FIXED]).median()),
        )
        if story == "matched":
            assert warm.groupby(ROLL_KEYS).state_before.nunique().eq(1).all()
            assert warm.groupby(ROLL_KEYS).path_sha256.nunique().eq(1).all()
            assert warm.groupby(ROLL_KEYS).fallback_upper.nunique().eq(1).all()
            assert partial["added_stage_stops"] == len(extra) == 5
            assert len(set(extra.origin.str[:10])) == 4
            assert not flags.loc[gain, REFIT].any()
            rescued = extra.merge(times.loc[gain].add_prefix("wall_").reset_index(), on=ROLL_KEYS, validate="one_to_one")
            partial["gains_vs_generic"] = int((flags[CONDITIONED] & ~flags[REFIT]).sum())
            partial["losses_vs_generic"] = int((~flags[CONDITIONED] & flags[REFIT]).sum())
        report[story] = dict(all=all_rows, warm=partial, episode_timing=episode_timing(panel))
    assert rescued is not None
    return report, rescued


def gap_pass(upper, lower):
    return upper - lower <= np.maximum(.002, 1e-4*np.abs(upper)) + 3e-6


def mechanism(roll, trace, rescued_frame):
    # For stopped conditional calls, the returned bracket is the post-hook
    # bracket. The native update records both deltas before returning.
    stopped = roll[
        roll.policy.eq("matched") & roll.warm_seed & roll.arm.eq(CONDITIONED)
        & roll.conditional_stopped.eq(1)
    ].copy()
    stopped["upper_pre"] = stopped.end_upper + stopped.conditional_improved_upper
    stopped["lower_pre"] = stopped.end_lower - stopped.conditional_improved_lower
    stopped["old"] = gap_pass(stopped.upper_pre, stopped.lower_pre)
    stopped["lower_only"] = gap_pass(stopped.upper_pre, stopped.end_lower)
    stopped["upper_only"] = gap_pass(stopped.end_upper, stopped.lower_pre)
    stopped["both"] = gap_pass(stopped.end_upper, stopped.end_lower)
    assert not stopped.old.any() and stopped.both.all()
    group = trace[trace.method.eq(FIXED)].copy()
    group["old"] = gap_pass(group.upper_pre, group.lower_pre)
    group["lower_only"] = gap_pass(group.upper_pre, group.lower_post)
    group["upper_only"] = gap_pass(group.upper_post, group.lower_pre)
    group["both"] = gap_pass(group.upper_post, group.lower_post)
    assert not group.old.any() and group.both.sum() == 52
    rescued = stopped.merge(rescued_frame[ROLL_KEYS], on=ROLL_KEYS, validate="one_to_one")
    assert len(rescued) == 5

    def counts(frame):
        frame = frame.loc[frame.both]
        below = frame.lower_only
        above = frame.upper_only
        return dict(passing_old=int(frame.old.sum()), passing_both=len(frame),
                    lower_only=int((below & ~above).sum()), upper_only=int((above & ~below).sum()),
                    either=int((below & above).sum()), both_needed=int((~below & ~above).sum()))

    return (dict(r4_fixed=dict(calls=len(group), **counts(group)),
                 r5_warm=counts(stopped), r5_warm_rescued=counts(rescued)), stopped)


def structure_report(raw, keys, base=FIXED, against_controls=None):
    by_rep = {}
    decisive = None
    extra = None
    for repeat, frame in budget(raw, .25).groupby("repeat"):
        stats, flags, times, gained, lost = compare(frame, keys, base=base)
        conditional = frame[frame.method.eq(CONDITIONED)].set_index(keys)
        stats["conditional_calls"] = int(conditional.conditional_attempts.sum())
        stats["modes_fixed"] = int(conditional.mode_fixed.sum())
        matching = set(flags[gained].index)
        controls = flags.drop(columns=CONDITIONED) if against_controls is None else flags[list(against_controls)]
        unique_beats = set(flags[flags[CONDITIONED] & ~controls.any(axis=1)].index)
        decisive = unique_beats if decisive is None else decisive & unique_beats
        extra = matching if extra is None else extra & matching
        by_rep[int(repeat)] = stats
    assert decisive is not None and extra is not None
    reduced_positions = [keys.index(key) for key in ISSUE]

    def physical(keys_set):
        a, b = reduced_positions
        return {(row[a].split("_soc_", 1)[0], row[b]) for row in keys_set}

    return dict(repeats=by_rep, repeated_extra_cases=len(extra), repeated_extra_issues=len(physical(extra)),
                repeated_all_controls_beat_cases=len(decisive),
                repeated_all_controls_beat_issues=sorted(physical(decisive))), decisive, extra


def short_stats(raw):
    result = {}
    for (limit, repeat), frame in raw.groupby(["budget_s", "repeat"]):
        statistics, *_ = compare(frame, ISSUE, base="extensive_cd_adaptive", against=ROLL_FIXED)
        result[f"{limit:g}s_repeat{repeat}"] = statistics
    assert result["0.125s_repeat1"]["certs"]["extensive_cd_adaptive"] == 48
    assert result["0.125s_repeat1"]["certs"][ROLL_FIXED] == 32
    return result


def archived_reduction(direct, retention):
    base = "gap_budget_dual_soc_chain"
    x = budget(direct[direct.cohort.eq("primary") & direct.paths.eq(800)], .25)
    p = x.pivot(index=ISSUE, columns="method", values="cutoff_upper")
    assert len(p) == 19
    scores = 100.*(p.subtract(p[base], axis=0)).div(p[base].abs(), axis=0)
    variants = retention.loc[retention.paths.eq(800)]
    res = {}
    for seconds, group in variants.groupby("budget_s"):
        q = group.pivot(index=ISSUE, columns="variant", values="cutoff_upper")
        reference = next(c for c in q.columns if c == base or c == "adaptive")
        deltas = 100.*(q.subtract(q[reference], axis=0)).div(q[reference].abs(), axis=0)
        assert len(q) == 19
        res[str(seconds)] = deltas.median().to_dict()
    return dict(windows=19, median_difference_pct=scores.median().to_dict(),
                original_certificates=x.groupby("method").strict_certificate.sum().to_dict(), retention=res)


def archived_risk(frame):
    homes = frame[frame["sample"].str.contains("residential6") & frame.policy.isin(("energy_only", "dual"))]
    return homes.groupby("policy")[["energy_cvar", "peak_cvar"]].mean().to_dict()


def cross_engine(raw, stress, mirror):
    report = {}
    for engine, group in raw.groupby("engine"):
        results_by_budget = {}
        for seconds, subset in group.groupby("budget_s"):
            result, *_ = compare(subset, ISSUE)
            earlier = subset[subset.method.eq("early_conditioned_refit")]
            result["early_trigger_calls"] = int(earlier.early_effective_call.astype(str).isin(("True", "1", "1.0")).sum())
            result["late_trigger_calls"] = int(subset[subset.method.eq(CONDITIONED)].conditional_attempts.sum())
            results_by_budget[str(seconds)] = result
        report[engine] = results_by_budget
    independent = {}
    for seconds, subset in mirror.groupby("budget_s"):
        independent[str(seconds)], *_ = compare(subset, ISSUE)
    pressure = {}
    for (engine, seconds, repeat), subset in stress.groupby(["engine", "budget_s", "repeat"]):
        pressure[f"{engine}/{seconds:g}/{repeat}"], *_ = compare(subset, ISSUE)
    assert report["scip"]["0.25"]["certs"][FIXED] == report["scip"]["0.25"]["certs"][CONDITIONED] == 25
    assert report["scip"]["0.25"]["certs"]["early_conditioned_refit"] == 24
    return dict(early_comparison=report, mirror_comparison=independent, pressure=pressure)


def json_output(report, path):
    def safe(value):
        if isinstance(value, dict):
            return {k: safe(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [safe(v) for v in value]
        if isinstance(value, np.generic):
            return safe(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    path.write_text(json.dumps(safe(report), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def figure(frame, picked, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.3,
                         "axes.labelsize": 8.5, "axes.titlesize": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    arm_info = ((ROLL_FIXED, "Fixed chain", "#596673", "--", "o"),
                (REFIT, "Fixed chain + refit", "#0072B2", ":", "^"),
                (CONDITIONED, "Proposed", "#BC4E16", "-", "s"))
    data = frame[frame.policy.eq("matched") & frame.warm_seed]
    plot, (a, b) = plt.subplots(1, 2, figsize=(7.04, 2.68),
                                gridspec_kw=dict(width_ratios=(1.11, 1)))
    for arm, label, color, style, symbol in arm_info:
        selected = data[data.arm.eq(arm)]
        times = 1e3 * selected.loc[selected.certified, "elapsed_s"].sort_values().to_numpy()
        x = np.r_[0, times, 250]
        y = np.r_[0, np.arange(1, len(times)+1), len(times)] / len(selected) * 100.
        a.step(x, y, where="post", label=label, color=color, linestyle=style, linewidth=1.45)
    a.set(xlim=(0, 250), ylim=(0, 100), xlabel="Elapsed wall time (ms)", ylabel="Certified issues (%)")
    a.set_xticks((0, 50, 100, 150, 200, 250))
    key = [Line2D([0], [0], color=color, label=label, linestyle=style, marker=symbol, markersize=3.8)
           for _, label, color, style, symbol in arm_info]
    a.legend(handles=key, loc="lower right", frameon=False, borderaxespad=.25, fontsize=8)
    a.set_title("(a) All 195 warm-start issues", loc="left")

    picked = picked.sort_values("origin")
    y = np.arange(len(picked))
    b.axvline(250, linestyle="--", color="#515151", alpha=.85, linewidth=.8)
    for arm, label, color, style, symbol in arm_info:
        offset = .13 if arm == ROLL_FIXED else -.13 if arm == REFIT else 0.
        b.scatter(1000.*picked["wall_" + arm], y + offset, marker=symbol,
                  color=color, edgecolors="white", linewidths=.3, s=32, clip_on=False)
    b.set(ylim=(-.45, len(picked)-.34), xlim=(45, 407), xlabel="Wall time to return (ms)")
    b.set_xticks((50, 125, 200, 250, 325, 400))
    b.set_yticks(y, pd.to_datetime(picked.origin).dt.strftime("%b %d %H:%M"))
    b.invert_yaxis()
    b.set_title("(b) Five issues newly certified", loc="left")
    b.grid(axis="y", color="#dddddd", linewidth=.6)
    a.grid(axis="y", color="#dddddd", linewidth=.6)
    for axis in (a, b):
        axis.set_axisbelow(True)
    plot.subplots_adjust(left=.11, bottom=.17, top=.89, right=.995, wspace=.52)
    plot.savefig(path, bbox_inches="tight", pad_inches=.035,
                 metadata={"Creator": "R7 evidence replay", "CreationDate": None, "ModDate": None})
    plt.close(plot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--figure", type=Path)
    cli = parser.parse_args()
    cli.out.mkdir(parents=True, exist_ok=True)
    base = cli.archive_root
    def read(path):
        return pd.read_csv(base / path, low_memory=False)

    r = read(MAIN)
    warm, recovered = rolling(r)
    mechanisms, working = mechanism(r, read("r4/attribution/results/trace_calls.csv"), recovered)
    boundary, *_ = structure_report(read("r5/conditional/soc_morales.csv"), ["sample", *ISSUE])
    primary, *_ = structure_report(read("r5/conditional/primary_final.csv"), ISSUE)
    stress = read(STRESS)
    pressure = {}
    for (sample, seconds, repeat), group in stress.groupby(["sample", "budget_s", "repeat"]):
        pressure[f"{sample}/{seconds:g}/{repeat}"], *_ = compare(group, ISSUE, base=ROLL_FIXED)
    f = read("r5/factorial/results/primary.csv")
    fixed_speed = {}
    for (n, repeat), rows in budget(f, .25).groupby(["paths", "repeat"]):
        fixed_speed[f"{n}/{repeat}"], *_ = compare(rows, ISSUE, base="explicit_compact", against=ROLL_FIXED)
    normal, *_ = structure_report(read("r6/households/matched.csv").query("paths == 800"), ISSUE)
    high, _, _ = structure_report(read("r6/households/high_export_matched.csv").query("paths == 800"), ISSUE)
    parameter_source = read("r6/model/results_complete.csv")
    model, *_ = structure_report(parameter_source, ["sample", *ISSUE, "initial_soc"],
                                 against_controls=(FIXED, REFIT, MORALES))
    configs = {}
    for label, group in parameter_source.groupby("sample"):
        within, *_ = structure_report(group, [*ISSUE, "initial_soc"],
                                      against_controls=(FIXED, REFIT, MORALES))
        configs[label] = within
    model["configs"] = configs
    model["repeat_ratio_range"] = [float(z) for z in np.quantile(
        [values["ratio"] for one in configs.values() for values in one["repeats"].values()], [0., 1.])]
    high_source = read("r6/households/high_export_matched.csv")
    high_case = high["repeated_all_controls_beat_issues"]
    assert high_case == [("residential_au_150", "2012-10-30 08:30:00")]
    sample, issue = high_case[0]
    specific = budget(high_source[high_source.site.eq(sample) & high_source.origin.eq(issue)
                                  & high_source.paths.eq(800)], .25)
    high["representative_case"] = specific[["origin", "site", "method", "repeat", "elapsed_s",
                                             "cutoff_upper", "cutoff_lower", "strict_certificate"]].to_dict("records")
    for key in ("primary", "stress"):
        path = f"r2/experiments/ablation/{key}_windows.csv"
        if key == "primary":
            first = read(path)
        else:
            second = read(path)
    overlap = first.merge(second, on=ISSUE, suffixes=("_primary","_stress"))
    assert len(overlap) == 1
    assert overlap.path_digest_primary.eq(overlap.path_digest_stress).all()
    assert overlap.time_digest_primary.eq(overlap.time_digest_stress).all()

    historical = read("r2/experiments/ablation/primary.csv")
    former = {}
    for repeat, frame in budget(historical, .25).groupby("repeat"):
        former[int(repeat)], *_ = compare(frame, ISSUE, base="condensed_inout", against="early_dual_soc_chain")
        for method, cluster in frame.groupby("method"):
            if method in (FIXED, "early_dual_soc_chain"):
                passed = cluster[cluster.chain_attempts.gt(0)]
                former[int(repeat)][method] = dict(
                    calls=int(passed.solver_calls.median()), chain_ms=float(1e3*passed.chain_wall.median()))
            elif method == "condensed_inout":
                former[int(repeat)][method] = dict(calls=int(cluster.solver_calls.median()))
    report = dict(
        source_sha256={p: sha256((base / p).read_bytes()).hexdigest() for p in INPUTS},
        warm=warm, mechanism=mechanisms, boundary=boundary, cold_primary=primary,
        fixed_speed=fixed_speed, historical_uncompressed=former, pressure=pressure,
        pressure_overlap=overlap[ISSUE+["path_digest_primary","time_digest_primary"]].to_dict("records"),
        normal=normal, high_export=high, parameter=model,
        small_path=short_stats(read("r5/factorial/results/small.csv")),
        cross_engine=cross_engine(read("r6/engine/fresh.csv"), read("r6/engine/stress.csv"),
                                  read("r5/backend/fresh.csv")),
        scenario_reduction=archived_reduction(read("r2/experiments/approx/direct_cutoff.csv"),
                                             read("r2/experiments/approx/retention_check.csv")),
        dual_risk=archived_risk(read("next_round/reviewer/scenarios/results/risk_scope_offline.csv")),
    )
    recovered.to_csv(cli.out / "warm_rescued_issues.csv", index=False)
    working.to_csv(cli.out / "warm_stopping_substitution.csv", index=False)
    json_output(report, cli.out / "r7_results.json")
    if cli.figure:
        cli.figure.parent.mkdir(parents=True, exist_ok=True)
        figure(r, recovered, cli.figure)
    print(cli.out / "r7_results.json")


if __name__ == "__main__":
    main()
