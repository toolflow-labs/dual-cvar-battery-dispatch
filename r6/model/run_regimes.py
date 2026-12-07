"""Matched portability benchmark for the explicit R5 exact dual-CVaR solver."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from unittest.mock import patch

for setting in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[setting] = "1"

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / name) for name in ("r5/conditional", "next_round/reviewer/literature")]
import run_benchmark as bench
import run_morales_chain
from refit import fixed_pattern
from screening import load_kernel
from cut_dispatch import Window


@dataclass(frozen=True)
class Regime:
    capacity: float = 200.
    power: float = 100.
    horizon: int = 48
    energy_weight: float = 3.
    peak_weight: float = 1.5
    tail_mass: float = .05


REGIMES = {
    "reference": Regime(),
    "capacity_2kwh": Regime(capacity=100.),
    "capacity_8kwh": Regime(capacity=400.),
    "power_1kw": Regime(power=50.),
    "power_3kw": Regime(power=150.),
    "horizon_12h": Regime(horizon=24),
    "half_risk_penalty": Regime(energy_weight=1.5, peak_weight=.75),
    "double_peak_penalty": Regime(peak_weight=3.),
    "tail_90pct": Regime(tail_mass=.10),
    "tail_975pct": Regime(tail_mass=.025),
}
ARMS = (bench.FIXED, bench.REFIT_ONLY, bench.MORALES_FIXED, bench.REFIT, bench.RECENTERED)
SCHEDULE = ((1, .25), (2, .25), (1, 1.25))
SOURCES = (
    ROOT / "r5/validation/fixtures/raw_residential4_800.npz",
    ROOT / "r5/validation/ausgrid_fixtures/residential_au_001_800.npz",
    ROOT / "r5/validation/ausgrid_fixtures/residential_au_003_800.npz",
)
ACTIVE_MODULES = (
    "coordinates", "convex_chain", "cut_dispatch", "exact_benders", "lagrange", "morales_current",
    "native_pipeline", "numerical", "prefix_direct", "scenario_scale", "structured_cvar",
)


def empirical_cvar(losses, probability):
    count = max(1, int(np.ceil(probability * len(losses))))
    threshold = np.sort(losses)[-count]
    return threshold + np.maximum(losses - threshold, 0.).mean() / probability


def physical_score(window, plan, regime):
    """Compute the complete objective independently of the native path kernel."""
    dt, eta = bench.cfg.DT, bench.cfg.ETA
    assert plan.shape == (window.h, 3) and np.isfinite(plan).all()
    charge, discharge, energy = plan.T
    np.testing.assert_allclose(energy, window.initial + dt * np.cumsum(eta * charge - discharge / eta),
                               atol=2e-6, rtol=0.)
    assert min(charge.min(), discharge.min()) >= -2e-6
    assert max(charge.max(), discharge.max()) <= regime.power + 2e-5
    assert np.minimum(charge, discharge).max() <= 1e-7
    assert energy.min() >= .1 * regime.capacity - 2e-5 and energy.max() <= .9 * regime.capacity + 2e-5
    net = window.net + charge - discharge
    export = np.maximum(-net, 0.)
    upward_risk = np.maximum(net - window.limit, 0.)
    energies = dt * (export + upward_risk).sum(axis=1)
    peaks = export[:, :8].max(axis=1)
    return float(dt * (np.maximum(net, 0.) @ window.prices - bench.cfg.EXPORT_PRICE * export.sum(axis=1)).mean()
                 + dt * bench.cfg.THROUGHPUT_WEIGHT * (charge + discharge).sum()
                 + bench.cfg.TERMINAL_WEIGHT * abs(energy[-1] - .5 * regime.capacity)
                 + bench.cfg.EXPECTED_LOSS_WEIGHT * energies.mean()
                 + regime.energy_weight * empirical_cvar(energies, regime.tail_mass)
                 + regime.peak_weight * empirical_cvar(peaks, regime.tail_mass))


@contextmanager
def parameter_context(regime, initial):
    """Patch every active consumer inside the worker, including the copied driver."""
    parameters = dict(POWER=regime.power, CVAR_WEIGHT=regime.energy_weight,
                      PEAK_WEIGHT=regime.peak_weight, TAIL_MASS=regime.tail_mass)
    with ExitStack() as stack:
        for name in ACTIVE_MODULES:
            namespace = vars(sys.modules[name])
            update = {key: value for key, value in parameters.items() if key in namespace}
            stack.enter_context(patch.dict(namespace, update))
        # R5 instruments the in-memory driver by compiling a separate global namespace.
        args = bench.INSTRUMENTED.__globals__
        stack.enter_context(patch.dict(args, {key: value for key, value in parameters.items() if key in args}))
        stack.enter_context(patch.object(bench.chain.replay, "CAPACITY", regime.capacity))
        stack.enter_context(patch.object(bench.chain.replay, "INITIAL", initial))
        stack.enter_context(patch.object(bench.chain.replay, "physical_score",
                                         lambda window, plan: physical_score(window, plan, regime)))
        yield


def build_panel(count_per_household):
    panel, manifest = [], []
    for source in SOURCES:
        site = source.stem.rsplit("_", 1)[0]
        with np.load(source) as data:
            origins = pd.DatetimeIndex(data["origins"])
            assert all((len(origins) == 40, origins.is_monotonic_increasing, origins.is_unique))
            # R5 used 12 equally spaced positions. Frozen release dates were never selected by runtime.
            for index in np.linspace(0, len(origins) - 1, count_per_household, dtype=int):
                for state in (.15, .85):
                    matrix = data["panel"][index]
                    targets = data["target"][index]
                    origin = str(origins[index])
                    case = site, origin, matrix, targets, float(data["limit"][index])
                    panel.append((case, state))
                    manifest.append(dict(source=str(source.relative_to(ROOT)), site=site, origin=origin,
                                         ordinal=int(index), initial_soc=state, paths=len(matrix),
                                         import_limit=float(data["limit"][index]),
                                         signal_sha256=sha256(matrix.tobytes()).hexdigest(),
                                         time_sha256=sha256(targets.tobytes()).hexdigest()))
    return panel, pd.DataFrame(manifest)


def measure_group(task):
    label, (site, origin, matrix, targets, import_limit), state, repeat, deadline, order = task
    regime = REGIMES[label]
    case = (site, origin, np.ascontiguousarray(matrix[:, :regime.horizon]),
            targets[:regime.horizon], import_limit)
    result = []
    with parameter_context(regime, regime.capacity * state):
        for index, arm in enumerate(order, 1):
            row = bench.measure(case, deadline, arm, external=True)
            tolerance = max(bench.cfg.ABS_TOL, bench.cfg.REL_TOL * abs(row["end_upper"])) + bench.cfg.NUM_TOL
            observed = row["elapsed_s"] <= deadline and row["end_upper"] - row["end_lower"] <= tolerance
            assert bool(row["strict_certificate"]) == observed
            result.append(dict(row, sample=label, repeat=repeat, order=index, initial_soc=state,
                               cpu=next(iter(os.sched_getaffinity(0))), **asdict(regime)))
    for period in ("end", "cutoff"):
        upper = min(row[f"{period}_upper"] for row in result)
        lower = max(row[f"{period}_lower"] for row in result)
        assert lower <= upper + 1e-4, (label, site, origin, state, period, lower, upper)
    return result


def jobs_for(regimes, panel, schedule):
    rng = np.random.default_rng(20261206)
    jobs = []
    # Interleave predefined regimes across positions to reduce load drift.
    for index in rng.permutation(len(panel)):
        case, state = panel[index]
        for seq in rng.permutation(len(schedule)):
            repeat, deadline = schedule[seq]
            for offset in rng.permutation(len(regimes)):
                rotate = (index + seq + offset) % len(ARMS)
                order = ARMS[rotate:] + ARMS[:rotate]
                if seq % 2:
                    order = order[::-1]
                jobs.append((regimes[offset], case, state, repeat, deadline, order))
    return jobs


KEYS = ["sample", "site", "origin", "initial_soc", "repeat", "budget_s"]


def summarize(raw):
    wide = raw.pivot(index=KEYS, columns="method",
                     values=["strict_certificate", "elapsed_s", "cutoff_lower", "cutoff_upper"])
    rows = []
    for keys, group in wide.groupby(level=["sample", "budget_s", "repeat"]):
        for arm in ARMS:
            hit = group.strict_certificate[arm].astype(bool)
            fixed = group.strict_certificate[bench.FIXED].astype(bool)
            generic = group.strict_certificate[bench.REFIT_ONLY].astype(bool)
            morales = group.strict_certificate[bench.MORALES_FIXED].astype(bool)
            both = hit & fixed
            ratios = group.elapsed_s[arm][both].astype(float) / group.elapsed_s[bench.FIXED][both].astype(float)
            lower = group.cutoff_lower[arm].astype(float)
            upper = group.cutoff_upper[arm].astype(float)
            gap = ((upper - lower) / upper.abs().clip(lower=1.)).replace(np.inf, np.nan)
            diag = raw[raw["sample"].eq(keys[0]) & raw.budget_s.eq(keys[1]) & raw.repeat.eq(keys[2]) & raw.method.eq(arm)]
            rows.append(dict(sample=keys[0], budget_s=keys[1], repeat=keys[2], arm=arm,
                             cases=len(group), hits=int(hit.sum()),
                             gain_vs_fixed=int((hit & ~fixed).sum()), loss_vs_fixed=int((fixed & ~hit).sum()),
                             gain_vs_generic=int((hit & ~generic).sum()), loss_vs_generic=int((generic & ~hit).sum()),
                             gain_vs_morales=int((hit & ~morales).sum()), loss_vs_morales=int((morales & ~hit).sum()),
                             paired_time_ratio=float(ratios.median()), cutoff_gap_pct=float(100. * gap.median()),
                             attempts=int(diag.conditional_attempts.sum()), mode_fixes=int(diag.mode_fixed.sum())))
    return pd.DataFrame(rows)


def provisional(out, jobs, cpus, batch_size, resume):
    recovered, todo = [], jobs
    if resume and out.exists():
        table = pd.read_csv(out)
        groups = table.groupby(KEYS)
        known = {key for key, values in groups if len(values) == len(ARMS) and set(values.method) == set(ARMS)}
        todo = []
        for job in jobs:
            sample, case, soc, repeat, limit, _ = job
            key = sample, case[0], case[1], soc, repeat, limit
            if key in known:
                recovered.append(groups.get_group(key))
            else:
                todo.append(job)
        if recovered:
            tmp = out.with_suffix(".resume")
            pd.concat(recovered, ignore_index=True).to_csv(tmp, index=False)
            tmp.replace(out)
    complete = len(recovered)
    print(f"model regimes: {complete} valid groups preserved, {len(todo)} pending", flush=True)
    with out.open("a" if complete else "w") as handle:
        for offset in range(0, len(todo), batch_size):
            with ProcessPoolExecutor(max_workers=len(cpus), mp_context=get_context("fork"),
                                     initializer=bench.chain.replay.assign_core, initargs=(cpus,)) as pool:
                for rows in pool.map(measure_group, todo[offset:offset + batch_size]):
                    pd.DataFrame(rows).to_csv(handle, index=False, header=complete == 0)
                    handle.flush()
                    complete += 1
            print(f"model regimes: {complete}/{len(jobs)} matched groups", flush=True)


def initialize(kernel_dir):
    coordinate = bench.chain.coordinate
    coordinate.TRANSFORM = coordinate.load_transform(kernel_dir / "lib_coordinate.so")
    coordinate.common.SCAN = coordinate.common.load_library(kernel_dir / "lib_scan.so")
    bench.chain.CHAIN_KERNEL = bench.chain.load_chain(kernel_dir / "lib_chain.so")
    bench.KERNEL = load_kernel(kernel_dir / "conditional_soc.so")
    bench.REFITTER = fixed_pattern
    bench.STRENGTHENER = run_morales_chain
    run_morales_chain.configure_selector(kernel_dir / "lib_morales.so")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--kernel-dir", type=Path, required=True)
    p.add_argument("--cpus", type=int, nargs="+", default=(5, 6))
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--count-per-home", type=int, default=12)
    p.add_argument("--regimes", nargs="+", choices=tuple(REGIMES), default=tuple(REGIMES))
    p.add_argument("--job-range", type=int, nargs=2, metavar=("START", "STOP"))
    p.add_argument("--primary-only", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    assert 0 < args.count_per_home <= 40 and args.batch_size > 0
    assert len(set(args.cpus)) == len(args.cpus) and set(args.cpus).issubset(os.sched_getaffinity(0))
    initialize(args.kernel_dir)
    panel, cases = build_panel(args.count_per_home)
    schedule = SCHEDULE[:1] if args.primary_only else SCHEDULE
    jobs = jobs_for(args.regimes, panel, schedule)
    if args.job_range:
        start, stop = args.job_range
        if not 0 <= start < stop <= len(jobs):
            p.error("Expected 0 <= START < STOP <= the size of the frozen job list")
        jobs = jobs[start:stop]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cases.to_csv(args.out.with_name(args.out.stem + "_windows.csv"), index=False)
    manifest = dict(regimes={key: asdict(REGIMES[key]) for key in args.regimes}, arms=ARMS, schedule=schedule,
                    samples_per_regime=len(panel), tasks=len(jobs), cpu=args.cpus,
                    highs=bench.cfg.highspy.Highs().version(), numpy=np.__version__,
                    kernels={lib.name: sha256(lib.read_bytes()).hexdigest() for lib in args.kernel_dir.glob("*.so")})
    if args.job_range:
        manifest["job_range"] = args.job_range
    current = json.dumps(manifest, indent=2) + "\n"
    metadata = args.out.with_name(args.out.stem + "_manifest.json")
    if args.resume and args.out.exists() and metadata.read_text() != current:
        raise ValueError("Replay settings have changed")
    metadata.write_text(current)
    provisional(args.out, jobs, args.cpus, args.batch_size, args.resume)
    raw = pd.read_csv(args.out)
    assert len(raw) == len(jobs) * len(ARMS)
    assert not raw.duplicated(KEYS + ["method"]).any() and raw.groupby(KEYS).method.nunique().eq(len(ARMS)).all()
    summarize(raw).to_csv(args.out.with_name(args.out.stem + "_summary.csv"), index=False)


if __name__ == "__main__":
    main()
