"""Matched current explicit/signed storage master comparison on one physical problem."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import inspect
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import textwrap
from time import perf_counter
from unittest.mock import patch

for setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import highspy
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in (
    "r2/experiments/ablation", "next_round/reviewer/method",
    "next_round/reviewer/scenarios", "next_round/reviewer/extensive",
)]
import lagrange
import run_ablation as cold
from condensed_master import condensed_soc
from convex_chain import GroupedSocChain
from native_pipeline import feasible_incumbent
from numerical import SafeStagePool
from scenario_scale import physical_score
from run_external import cases as external_cases


EXPLICIT = "explicit_compact"
FIXED = "explicit_fixed_chain"
SIGNED = "signed_compact"
COMBINED = "signed_fixed_chain"
ARMS = (EXPLICIT, FIXED, SIGNED, COMBINED)
MORALES = "explicit_morales"
MORALES_FIXED = "explicit_morales_fixed_chain"
STRONG_ARMS = ARMS + (MORALES, MORALES_FIXED)
SHORT = ((1, .125), (1, .25), (2, .25), (1, 1.25))
LONG = ((1, .125), (1, .25), (2, .25), (1, 1.25), (1, 5.))
DIAGNOSTICS = cold.chain.DIAGNOSTICS + cold.chain.CHAIN_DIAGNOSTICS
LINKED = dict(scan="next_round/kernel/path_scan.cpp",
              transform="next_round/reviewer/coords/support_rows.cpp",
              chain="next_round/reviewer/method/soc_relaxation_adaptive.cpp",
              morales="next_round/reviewer/literature/morales_selector.cpp")
WarmBatterySolver = None
BACKEND = "highs"


def setup(build_dir=None):
    """Compile from the frozen sources or reuse the local kernels."""
    if build_dir is None:
        build_dir = Path(tempfile.mkdtemp(prefix="r5-factorial-"))
    build_dir = Path(build_dir)
    build_dir.mkdir(parents=True, exist_ok=True)
    libraries = {name: build_dir / (name + ".so") for name in LINKED}
    for name, source in LINKED.items():
        if not libraries[name].exists():
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-fPIC", "-shared",
                 str(ROOT / source), "-o", str(libraries[name])], check=True,
            )
    coordinate = cold.chain.coordinate
    coordinate.TRANSFORM = coordinate.load_transform(libraries["transform"])
    coordinate.common.SCAN = coordinate.common.load_library(libraries["scan"])
    cold.extensive.SCAN = coordinate.common.SCAN
    cold.chain.CHAIN_KERNEL = cold.chain.load_chain(libraries["chain"])
    sys.path.insert(0, str(ROOT / "next_round/reviewer/literature"))
    from morales_current import configure_selector
    configure_selector(libraries["morales"])
    return libraries


def warm_battery_solver():
    """Add an equal shifted incumbent and fresh cuts without forking the R4 loop."""
    global WarmBatterySolver
    if WarmBatterySolver is None:
        source = textwrap.dedent(inspect.getsource(lagrange.BatterySolver.__call__))
        anchor = "cuts = risk.separate(solver, seed, promote=False)\n"
        extension = textwrap.dedent("""\
            seed_plan = getattr(self, "warm_plan", None)
            if seed_plan is not None:
                saved = np.r_[window.encode(seed_plan), np.zeros(solver.getNumCol() - 5 * window.h)]
                best, upper = exact_benders.incumbent(window, saved, best, upper)
                adopted = np.array_equal(best, seed_plan) or np.max(np.abs(best - seed_plan)) < 1e-6
                if self.seed_nonimproving or adopted:
                    margins.seed(solver, window, best if adopted else seed_plan)
                    cuts += risk.separate(solver, saved, promote=False)
            """)
        if source.count(anchor) != 1:
            raise RuntimeError("The frozen R4 seed location changed.")
        source = source.replace(anchor, anchor + textwrap.indent(extension, "    "))
        source = source.replace("margins = PrefixStagePool(window, lp)",
                                "margins = self.stage_pool(window, lp)", 1)
        namespace = dict(vars(lagrange))
        exec(compile(source, "<frozen R4 solver plus shifted seed>", "exec"), namespace)
        WarmBatterySolver = type("WarmBatterySolver", (lagrange.BatterySolver,),
                                 {"__call__": namespace["__call__"]})
    return WarmBatterySolver


@contextmanager
def settings(arm, horizon, *, warm_plan=None, guarded=False, seed_nonimproving=False):
    """Use a common formulation/chain interface and identical scenario scoring."""
    if arm not in STRONG_ARMS:
        raise ValueError(arm)
    chain = cold.chain
    coordinate = chain.coordinate
    explicit = arm in (EXPLICIT, FIXED, MORALES, MORALES_FIXED)
    method = chain.CHAIN_GROUPED if arm in (FIXED, COMBINED, MORALES_FIXED) else chain.BASELINE
    mode = coordinate.EXPLICIT if explicit else coordinate.common.CONDENSED_POSITIVE
    with ExitStack() as stack:
        stack.enter_context(coordinate.settings(mode, horizon))
        if not explicit:
            assert chain.exact_benders.add_soc_bounds is condensed_soc
        if arm in (MORALES, MORALES_FIXED):
            from morales_current import strengthen_window
            from run_morales_chain import with_physical_cuts

            master = chain.exact_benders.add_soc_bounds

            def construct(window, *, integral, epigraphs=0):
                return strengthen_window(master, window, integral=integral,
                                         epigraphs=epigraphs, explicit=True)

            counts = {"cuts": 0}
            stack.enter_context(patch.object(chain.exact_benders, "add_soc_bounds", construct))
            for cls in (lagrange.NativeViolationOnly, lagrange.LabeledRisk):
                stack.enter_context(patch.object(
                    cls, "separate", with_physical_cuts(cls.separate, counts)))
        if guarded:
            stack.enter_context(patch.object(lagrange, "PrefixStagePool", SafeStagePool))
        implementation = warm_battery_solver() if warm_plan is not None else lagrange.BatterySolver
        optimizer = implementation(coordinate.common.SCAN, method,
                                   chain=chain.CHAIN_KERNEL, explicit=explicit)
        if warm_plan is not None:
            optimizer.warm_plan = warm_plan
            optimizer.stage_pool = lagrange.PrefixStagePool
            optimizer.seed_nonimproving = seed_nonimproving

        def score(window, values, plan, upper):
            return feasible_incumbent(optimizer.risk, window, values, plan, upper)

        stack.enter_context(patch.object(chain.exact_benders, "incumbent", score))
        yield optimizer
        if arm in (MORALES, MORALES_FIXED):
            optimizer.data["physical_cuts"] = counts["cuts"]


def solve(window, budget, *, arm, warm_plan=None, start=None, guarded=True, seed_nonimproving=False):
    """Return the original solver Result and its diagnostics; initialize with setup()."""
    if start is None:
        start = perf_counter()
    if warm_plan is not None:
        physical_score(window, warm_plan)
    with settings(arm, window.h, warm_plan=warm_plan, guarded=guarded,
                  seed_nonimproving=seed_nonimproving) as optimizer:
        result = optimizer(window, budget=budget, start=start)
    return result, dict(optimizer.data)


def fixture_panels(transfer_paths=(), selected=None):
    coordinate = cold.chain.coordinate
    selected = ({"primary", "stress", "stress_strong", "external", "small", "transfer"}
                if selected is None else set(selected))
    specs = {}
    if "primary" in selected:
        dates, _ = cold.later_dates(*coordinate.common.prepare())
        assert len(dates) == 184
        specs["primary"] = (dates, SHORT, False, ARMS)
    if selected.intersection(("stress", "stress_strong", "small")):
        held, _ = coordinate.common.evaluation_set(include_legacy_ausgrid="small" in selected)
        if selected.intersection(("stress", "stress_strong")):
            stress = coordinate.previous_hard_cases(held)
            assert len(stress) == 3
            specs["stress"] = (stress, LONG, False, ARMS)
            specs["stress_strong"] = (stress, LONG, False, STRONG_ARMS)
        if "small" in selected:
            small = [case for case in held if case[0] == "ausgrid_100"]
            assert len(small) == 48
            specs["small"] = (small, SHORT, False, ARMS + cold.EXTENSIVE_ARMS)
    if "external" in selected:
        external = list(external_cases("strict")) + list(external_cases("ausgrid"))
        specs["external"] = (external, SHORT, True, ARMS)
    if "transfer" in selected and transfer_paths:
        transfer = []
        for path in transfer_paths:
            with np.load(path, allow_pickle=False) as inputs:
                limits = np.broadcast_to(inputs["limit"], (len(inputs["panel"]),))
                for origin, net, target, limit in zip(inputs["origins"], inputs["panel"],
                                                       inputs["target"], limits, strict=True):
                    transfer.append((path.stem, "transfer", (
                        path.stem.rsplit("_", 1)[0], str(origin), net, target, float(limit))))
        specs["transfer"] = (transfer, SHORT, True, ARMS)
    return specs


def archived_stress():
    replay = cold.replay
    ledger = pd.read_csv(Path(__file__).parent / "fixtures/f800_history.csv",
                         parse_dates=["origin", "historical_origin", "historical_last"])
    ledger = ledger.set_index("origin")
    series = replay.complete_series("f")
    cases = []
    for date in replay.DATES[1:]:
        for slot in replay.ISSUE_SLOTS:
            _, chosen, paths, times, index = replay.choose_paths(series, date, slot)
            origin = series.index[index]
            frozen = ledger.loc[origin].sort_values("rank")
            assert len(chosen) == len(frozen) == 800
            np.testing.assert_array_equal(series.index[chosen], frozen.historical_origin)
            np.testing.assert_array_equal(series.index[chosen + len(times) - 1], frozen.historical_last)
            cases.append(("historical_hard_f800", "hard_archive",
                          ("f", str(origin), paths, times, replay.LIMIT)))
    assert len(cases) == 12
    return cases, LONG, False, STRONG_ARMS


def case_run(task):
    panel = task[2][0]
    guarded = panel in ("external", "transfer")
    if BACKEND == "highs":
        return timed_case(task, guarded)
    from cross_engine import next_scip
    from scip_dual import ScipDualBackend

    with (patch.object(cold.chain.exact_benders, "highs_model", ScipDualBackend),
          patch.object(cold.chain.exact_benders, "elapsed_run", next_scip)):
        return timed_case(task, guarded)


def timed_case(task, guarded):
    sample, repeat, (panel, case, budget, arms) = task
    rows = []
    for position, arm in enumerate(arms, 1):
        if arm in cold.EXTENSIVE_ARMS:
            row = cold.extensive.evaluate_native(case, budget, arm, sample, panel, repeat,
                                                 position, "highs")
            row.update(dict.fromkeys(DIAGNOSTICS, np.nan))
            row["cutoff_chain_lower"] = np.nan
            row["physical_cuts"] = np.nan
        else:
            chain_lower = -np.inf

            with settings(arm, case[2].shape[1], guarded=guarded) as optimizer:
                def tracked(window, *, budget, start, method):
                    native = GroupedSocChain.evaluate_chain

                    def record(chain, dual):
                        nonlocal chain_lower
                        bound, rates = native(chain, dual)
                        if perf_counter() - start <= budget:
                            chain_lower = max(bound, chain_lower)
                        return bound, rates

                    with patch.object(GroupedSocChain, "evaluate_chain", record):
                        return optimizer(window, budget=budget, start=start, method=method)

                cold.chain.replay.SOLVERS[arm] = (cold.chain.exact_benders, tracked)
                row = cold.chain.measure(case, budget, arm, strengthened=True)
            row.update({key: optimizer.data[key] for key in DIAGNOSTICS})
            row["physical_cuts"] = optimizer.data["physical_cuts"]
            row["cutoff_chain_lower"] = chain_lower
            row["cutoff_lower"] = max(row["cutoff_lower"], chain_lower)
        row.update(sample=sample, repeat=repeat, order=position, backend=BACKEND, panel=panel,
                   cpu=next(iter(os.sched_getaffinity(0))))
        rows.append(row)
    assert max(row["end_lower"] for row in rows) <= min(row["end_upper"] for row in rows) + 1e-4
    assert max(row["cutoff_lower"] for row in rows) <= min(row["cutoff_upper"] for row in rows) + 1e-4
    return rows


def independent(cases, guarded):
    from audit_exact_benders import native_milp
    from cut_dispatch import Window

    output = []
    for sample in sorted({sample for sample, _, _ in cases}):
        pool = [case for label, _, case in cases if label == sample]
        for site, origin, net, targets, limit in (pool[0], pool[-1]):
            for horizon, size, initial in ((8, 17, 20.001), (12, 29, 179.999)):
                window = Window.make(net[:size, :horizon], targets[:horizon], initial, limit=limit)
                reference = native_milp(window)
                assert reference.success
                for arm in ARMS:
                    result, metrics = solve(window, 2.5, arm=arm, guarded=guarded)
                    score = physical_score(window, result.plan)
                    np.testing.assert_allclose(result.objective, score, rtol=0., atol=8e-8)
                    assert result.tight and result.bound <= reference.fun+1e-5 <= score+2e-5
                    output.append(dict(sample=sample, site=site, origin=origin, horizon=horizon,
                                       size=size, initial=initial, label=arm, lower=result.bound,
                                       independent=reference.fun, candidate=score, **metrics))
    return pd.DataFrame(output)


def run_panel(name, spec, out, cpus, smoke, resume, skip_audit, libraries):
    from concurrent.futures import ProcessPoolExecutor

    cases, stages, guarded, arms = spec
    if smoke:
        cases = cases[:smoke]
    if name in ("external", "transfer"):
        cases = [(sample, name, case) for sample, _, case in cases]
    archive = out / (name + ".csv")
    cold.case_manifest(cases).to_csv(out / (name + "_windows.csv"), index=False)
    if not skip_audit:
        independent(cases, guarded).to_csv(out / (name + "_independent.csv"), index=False)
    jobs = cold.phase_jobs(cases, arms, stages)
    from csv import DictReader, DictWriter

    recorded = {}
    if resume and archive.exists():
        with archive.open() as stream:
            for row in DictReader(stream):
                if row.get("cpu") is not None:
                    row.setdefault("physical_cuts", "0")
                    recorded.setdefault(cold.row_key(row), []).append(row)
    completed = [recorded[cold.job_key(job)] for job in jobs
                 if tuple(r["method"] for r in recorded.get(cold.job_key(job), ())) == job[-1][-1]]
    done = {cold.row_key(rows[0]) for rows in completed}
    todo = [job for job in jobs if cold.job_key(job) not in done]
    print(f"{name}: {len(done)} recovered; {len(todo)} four-arm tasks scheduled", flush=True)
    with archive.open("w", newline="") as stream:
        writer = None
        for rows in completed:
            if writer is None:
                writer = DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
            writer.writerows(rows)
        block = 12 if name == "small" else 64
        for begin in range(0, len(todo), block):
            with ProcessPoolExecutor(max_workers=len(cpus), initializer=cold.replay.assign_core,
                                     initargs=(cpus,)) as pool:
                groups = pool.map(case_run, todo[begin:begin + block])
                for index, rows in enumerate(groups, begin + 1):
                    if writer is None:
                        writer = DictWriter(stream, fieldnames=rows[0].keys())
                        writer.writeheader()
                    writer.writerows(rows)
                    stream.flush()
                    if index == len(todo) or index % 35 == 0:
                        print(f"{name}: {index}/{len(todo)} new groups", flush=True)
    raw = pd.read_csv(archive)
    keys = ["sample", "site", "origin", "paths", "budget_s", "repeat"]
    assert len(raw) == len(cases) * len(stages) * len(arms)
    assert raw.groupby(keys).method.nunique().eq(len(arms)).all()
    assert not raw.duplicated(keys + ["method"]).any()
    assert raw.cpu.isin(cpus).all()
    assert raw.release_s.le(raw.budget_s).all()
    tol = np.maximum(.002, 1e-4*raw.cutoff_upper.abs()) + 3e-6
    mask = raw.strict_certificate
    assert ((raw.cutoff_upper[mask]-raw.cutoff_lower[mask]) <= tol[mask] + 1e-9).all()
    from summarize_factorial import summaries

    summaries(raw, out / name)
    manifest = dict(panel=name, cases=len(cases), stages=stages, arms=arms, cores=cpus, backend=BACKEND,
                    recovered_groups=len(done), groups_measured_this_launch=len(todo),
                    python=platform.python_version(), platform=platform.platform(),
                    highs=highspy.Highs().version(), numpy=np.__version__, pandas=pd.__version__,
                    cpu_model=next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                                   if line.startswith("model name")),
                    compiler=subprocess.check_output(["g++", "--version"], text=True).splitlines()[0],
                    libraries={k: sha256(Path(v).read_bytes()).hexdigest() for k, v in libraries.items()})
    (out / (name + "_manifest.json")).write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    global BACKEND
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", nargs="+", choices=("primary", "stress", "external", "small", "transfer",
                                                        "hard_archive", "stress_strong"),
                        default=["primary", "stress", "external", "small"])
    parser.add_argument("--transfer-fixture", type=Path, nargs="+", default=[])
    parser.add_argument("--backend", choices=("highs", "scip"), default="highs")
    parser.add_argument("--cores", nargs="+", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build", type=Path, default=Path(__file__).resolve().parent / "build")
    parser.add_argument("--smoke", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    args = parser.parse_args()
    if len(args.cores) != len(set(args.cores)) or not set(args.cores) <= os.sched_getaffinity(0):
        parser.error("Use dedicated and distinct affinity cores")
    args.out.mkdir(parents=True, exist_ok=True)
    libraries = setup(args.build)
    panels = fixture_panels(args.transfer_fixture, args.panels)
    BACKEND = args.backend
    for name in args.panels:
        spec = archived_stress() if name == "hard_archive" else panels[name]
        if BACKEND == "scip":
            cases, _, guarded, alternatives = spec
            assert alternatives == ARMS, "Second-backend replay is for the four compact methods."
            # Fixed, equally spaced indices per sample, site and path count. This
            # replication is sized for a backend check, not a new held-out panel.
            groups = {}
            for case in cases:
                sample, _, payload = case
                if len(payload[2]) == 800:
                    groups.setdefault((sample, payload[0]), []).append(case)
            cases = [group[index] for group in groups.values()
                     for index in np.linspace(0, len(group) - 1, min(len(group), 6), dtype=int)]
            spec = (cases, ((1, .25), (1, 1.25), (1, 2.5)), guarded, alternatives)
        run_panel(name, spec, args.out, args.cores, args.smoke, args.resume, args.skip_audit, libraries)


if __name__ == "__main__":
    main()
