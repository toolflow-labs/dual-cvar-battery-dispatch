"""Run the Benders and whole-path implementations over the shared panel."""

import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common_panel import fixed_jobs, run_exact, write_jobs, replay
import exact_benders

for method in ("benders", "benders_primal_dual"):
    replay.SOLVERS[method] = (exact_benders, exact_benders.solve)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", nargs="+", type=float, default=[1.25, 2.5, .25])
    parser.add_argument("--cores", nargs="+", type=int, default=[4, 5])
    parser.add_argument("--out", type=Path, default=HERE / "paired_benders.csv")
    parser.add_argument("--methods", nargs="+", choices=replay.SOLVERS,
                        default=["benders", "lazy_hull"])
    args = parser.parse_args()
    write_jobs(args.out, fixed_jobs(args.budget, args.methods), run_exact, args.cores)


if __name__ == "__main__":
    main()
