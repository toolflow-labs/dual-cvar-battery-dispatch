# Fast optimality certification for risk-aware grid-connected battery scheduling under dual CVaR penalties

The solver minimizes the same empirical objective on every issued path. Its SOC chain provides a lower bound and uses sign-conditioned trajectories to propose feasible battery schedules for fixed-pattern refinement. Certification combines the final bound, an independent numerical score, and the wall-clock cutoff. The code evaluates cumulative exchange loss and near-term peak export CVaR.

## Reproduce

Use GNU/Linux (or WSL2 on x86-64), Python 3.12 with `venv`, and `g++` with C++17 support. Run from a fresh checkout. The launcher installs the pinned Python dependencies in a local environment and compiles the native kernels. No downloaded data are needed for the default check.

```bash
./reproduce.sh
```

The default run verifies the numeric tables from the frozen public benchmark records, checks 54 conditioned LPs and 156 branches of the original physical MILP, checks 14 fixed-mode refits, compares four study arms with an independent synthetic MILP, and tests the SCIP–HiGHS mirror. It writes the new evidence under `derived/smoke_*/`. Use `./reproduce.sh verify` for the frozen public records alone.

For fresh runs using the published meter data:

```bash
./reproduce.sh public-smoke
./reproduce.sh public
```

Both commands download and hash-check the four original files in [DATA.md](DATA.md). They rebuild the UMass, CoSSMic, and Ausgrid inputs locally. The first command runs small matched jobs and checks the input ledger. The second runs the matched CoSSMic replay and strengthened controls, UMass size and pressure panels and 19-window scenario-reduction study, ordinary and higher-export Ausgrid households, parameter and SOC transfer, SCIP transfer, and risk-scope audits.

For a single source use `--dataset umass`, `--dataset cossmic` or `--dataset ausgrid`. The default uses the first CPU in the current affinity set. Several free logical CPUs reduce turnaround time with one solver thread per run.

```bash
./reproduce.sh public --dataset umass --out derived/fresh_umass
./reproduce.sh public-smoke --offline --data-dir /path/to/public/downloads --out derived/cached_test
```

For a clean run, choose an output path that does not exist yet. Full panels can take hours. Certificate counts at a wall-clock cutoff may change with hardware, solver load, build environment and library versions. Archived numerical outputs and fresh timing runs are reported separately. The published five-arm timing repeat used a separate NumPy version documented in the original run record. The launcher uses the reference environment in `requirements.txt` for fresh comparisons.

## Code and evidence

| Task | Location |
| --- | --- |
| Grouped SOC chain, sign-conditioned lower bounds, screened modes and fixed-pattern refit | `next_round/reviewer/method/`, `r5/conditional/` |
| CoSSMic rolling replay and strengthened control | `r5/rolling_conditional/`, `r7/edits/results/warm_strong/` |
| Published public scenario construction | `scripts/fetch_public_data.py`, `r5/validation/`, `r6/households/` |
| UMass scenario reduction and independent original-path objective checks | `experiments/public/reduction/` |
| Frozen public timings and scalar objectives used to check result tables | `reference/` |
| Field replay drivers for approved users of the transformer meter series | [experiments/field/README.md](experiments/field/README.md) |

The public source and benchmark manifests preserve the original data selection and
solver settings where the source measurements can be retrieved. The older
auxiliary 100-path Ausgrid comparator used a separate frozen upstream forecast
that is outside the public-data reconstruction. Its archived scalar records can
be audited with `verify`. [DATA.md](DATA.md) lists the original public meter
downloads and their terms. Obtain field measurements from the data holder and
keep all field inputs and outputs outside the checkout.

The authored code is available under the [MIT License](LICENSE). Upstream tools
and linked datasets retain their respective terms.
