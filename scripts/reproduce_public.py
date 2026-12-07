"""Run verified public benchmarks from this checkout on Linux."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import strftime

import pandas as pd

from fetch_public_data import AUSGRID

ROOT = Path(__file__).resolve().parents[1]
THREADS = dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS"), "1")
BENCHMARK_ARMS = (
    "condensed_inout", "grouped_dual_soc_chain",
    "fixed_mode_refit_only", "conditional_refit_recentered_tail",
)


def run(name, *options):
    command = [sys.executable, str(ROOT / name), *map(str, options)]
    print("+", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=os.environ | THREADS, check=True)


def smoke(output, kernel):
    run("r5/conditional/build.py", "--out", kernel)
    run("r5/audit/verify_conditioned_chain.py", "--kernel", kernel / "conditional_soc.so",
        "--cases", 4, "--out", output / "conditioned_lp.csv")
    run("scripts/synthetic_certification.py", "--kernel-dir", kernel,
        "--out", output / "synthetic_certification.json")
    run("r5/conditional/independent/check_original.py", "--kernel-dir", kernel,
        "--kernel", kernel / "conditional_soc.so", "--out-dir", output / "physical_model_audit")
    run("r5/backend/audit_mirror.py", "--out", output / "scip_mirror.json")
    run("scripts/frozen_results.py", "--out", output / "frozen_public_results.json")
    observed = pd.read_csv(output / "conditioned_lp.csv")
    assert len(observed) == 54 and observed.error.abs().max() <= 1e-7
    refit = pd.read_csv(output / "physical_model_audit" / "check_refit.csv")
    branches = pd.read_csv(output / "physical_model_audit" / "check_original.csv")
    assert len(refit) == 14 and len(branches) == 156


def agree(fresh, original):
    fields = ["site", "origin", "paths", "path_digest", "time_digest"]
    inputs = [pd.read_csv(path, usecols=fields)[fields] for path in (fresh, original)]
    pd.testing.assert_frame_equal(*inputs, check_dtype=False)


def build_cossmic(out):
    fixtures = ROOT / "r5/validation/fixtures"
    cut = fixtures / "opsd_2020-04-15_residential4_15min.csv.gz"
    run("r5/validation/freeze_external.py", "--source", cut, "--out", out,
        "--archived-column-subset")
    agree(out / "cossmic4_windows.csv", fixtures / "cossmic4_windows.csv")
    for path in out.glob("*.npz"):
        shutil.copyfile(path, fixtures / path.name)


def build_ausgrid(out, data_dir):
    out.mkdir()
    archive = data_dir / AUSGRID
    run("r5/validation/freeze_ausgrid.py", "--source", archive, "--out", out / "first_two")
    local = ROOT / "r5/validation/ausgrid_fixtures"
    local.mkdir(parents=True, exist_ok=True)
    for path in (out / "first_two").glob("*.npz"):
        shutil.copyfile(path, local / path.name)
    for panel, flag in (("fixtures", ()), ("high_export_fixtures", ("--high-export",))):
        run("r6/households/freeze_panel.py", "--source", archive, "--out", out / panel, *flag)
        agree(out / panel / "windows.csv", ROOT / "r6/households" / panel / "windows.csv")


def cossmic(out, cores, quick):
    flag = ("--smoke",) if quick else ()
    run("r5/rolling_conditional/replay_conditional.py", "--cpus", *cores,
        "--out", out / "warm" / "matched_and_closed.csv", *flag)
    run("r7/edits/results/warm_strong/replay.py", "--cores", *cores,
        "--out", out / "warm_strong" / "matched.csv", "--repeats", 1 if quick else 2, *flag)
    for label, rows in (("warm/matched_and_closed.csv", 96), ("warm_strong/matched.csv", 30)):
        if quick:
            assert len(pd.read_csv(out / label)) == rows
    if not quick:
        run("r7/audit/paired_coverage.py", out / "warm/matched_and_closed.csv",
            "--output", out / "warm_coverage.json")
        run("r7/audit/paired_coverage.py", out / "warm_strong/matched.csv",
            "--output", out / "warm_strong_coverage.json")


def umass(out, cores, kernel, quick):
    if quick:
        # The revised reduction benchmark checks 19 original input identities.
        # Its small rerun samples two of those windows after checking all 19.
        run("experiments/public/reduction/run_matched.py", "--cores", *cores,
            "--out", out / "umass_reduction", "--smoke-windows", 2)
        return
    for panel in ("primary", "stress"):
        run("r5/conditional/run_benchmark.py", "--panel", panel, "--cpus", *cores,
            "--arms", *BENCHMARK_ARMS, "conditional_with_fixed_mode_refit", "--kernel-dir", kernel,
            "--extension", kernel / "conditional_soc.so", "--out", out / f"umass_{panel}.csv")
    run("r5/audit/run_pressure_faceoff.py", "--cores", *cores,
        "--extension", kernel / "conditional_soc.so", "--include-earlier",
        "--out", out / "umass_pressure.csv")
    run("r5/factorial/run_factorial.py", "--panels", "primary", "--cores", *cores,
        "--out", out / "umass_nested_scale", "--build", out / "umass_factorial_kernels",
        "--skip-audit")
    run("experiments/public/reduction/run_matched.py", "--cores", *cores,
        "--out", out / "umass_reduction")
    run("experiments/public/reduction/audit_matched.py", out / "umass_reduction")


def ausgrid(out, cores, kernel, quick):
    for name in ("fixtures", "high_export_fixtures"):
        run("r6/households/run_panel.py", "--input", out / "ausgrid_inputs" / name,
            "--kernel-dir", kernel, "--cores", *cores, "--out", out / f"{name}.csv",
            *(("--smoke",) if quick else ()))
        if quick:
            assert len(pd.read_csv(out / f"{name}.csv")) == 40


def combined(out, cores, kernel, quick):
    if quick:
        run("r5/backend/run_conditional_scip.py", "--panel", "fresh", "--cores", *cores,
            "--kernel-dir", kernel, "--smoke", 2, "--out", out / "scip.csv")
        assert len(pd.read_csv(out / "scip.csv")) == 24
        return
    run("r5/conditional/run_soc_transfer.py", "--strong", "--cpus", *cores,
        "--kernel-dir", kernel, "--extension", kernel / "conditional_soc.so",
        "--morales-selector", kernel / "lib_morales.so", "--out", out / "soc_sensitivity.csv")
    run("r5/backend/run_conditional_scip.py", "--panel", "fresh", "--cores", *cores,
        "--kernel-dir", kernel, "--out", out / "scip.csv")
    run("r6/model/run_regimes.py", "--cpus", *cores,
        "--kernel-dir", kernel, "--out", out / "parameter_regimes.csv")
    run("r6/model/audit_regimes.py", "--kernel-dir", kernel, "--out", out / "parameter_audit.csv")
    run("r6/scope/verify_risk_scope.py", "--dates", 6, "--out", out / "risk_scope")
    run("r6/scope/audit_geometry.py", "--kernel", out / "risk_scope" / "generic_graph.so",
        "--out", out / "risk_scope" / "geometry.csv")
    run("r6/scope/audit_full_envelope.py", "--kernel", out / "risk_scope" / "generic_graph.so",
        "--out", out / "risk_scope" / "full_envelope.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("smoke", "verify", "public", "public-smoke"))
    p.add_argument("--dataset", choices=("all", "umass", "cossmic", "ausgrid"), default="all")
    p.add_argument("--cores", nargs="+", type=int)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data/public_raw")
    p.add_argument("--offline", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not hasattr(os, "sched_getaffinity"):
        p.error("Use Linux (including WSL2) with Python 3.12 and GNU C++17.")
    available = sorted(os.sched_getaffinity(0))
    cores = args.cores or available[:1]
    if len(set(cores)) != len(cores) or not set(cores).issubset(available):
        p.error(f"Select distinct logical CPUs from {available}.")
    output = (args.out or ROOT / "derived" / f"{args.mode}_{strftime('%Y%m%d_%H%M%S')}").resolve()
    output.mkdir(parents=True, exist_ok=False)
    if args.mode == "verify":
        run("scripts/frozen_results.py", "--out", output / "frozen_public_results.json")
        return
    kernel = output / "kernels"
    smoke(output, kernel)
    if args.mode == "smoke":
        return
    data = args.data_dir.resolve()
    run("scripts/fetch_public_data.py", args.dataset, "--data-dir", data,
        *(("--offline",) if args.offline else ()))
    quick = args.mode == "public-smoke"
    if args.dataset in ("umass", "all"):
        run("qualify_round/bess_external/prepare_external.py")
        umass(output, cores, kernel, quick)
    if args.dataset in ("cossmic", "all"):
        build_cossmic(output / "cossmic_inputs")
        cossmic(output, cores, quick)
    if args.dataset in ("ausgrid", "all"):
        build_ausgrid(output / "ausgrid_inputs", data)
        ausgrid(output, cores, kernel, quick)
    if args.dataset == "all":
        combined(output, cores, kernel, quick)
    (output / "run.json").write_text(
        json.dumps({"mode": args.mode, "dataset": args.dataset, "cores": cores,
                    "fresh_run": True, "matches_archived_wall_clock_required": False}, indent=2) + "\n",
        encoding="utf-8",
    )
    print("Completed public replication:", output)


if __name__ == "__main__":
    os.environ.update(THREADS)
    main()
