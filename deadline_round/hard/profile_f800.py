"""Replay the first F/800 window with native HiGHS phase logging."""

from pathlib import Path
import csv

from diagnose_f800 import lazy_marginal, read_cases, replay

HERE = Path(__file__).resolve().parent


def main():
    first = next(read_cases())
    index, origin, panel, stamps = first
    solver_factory = lazy_marginal.highs_model

    def logged_factory():
        solver = solver_factory()
        solver.setOptionValue("output_flag", True)
        solver.setOptionValue("log_to_console", False)
        solver.setOptionValue("log_file", str(HERE / "native_lazy_5s.log"))
        return solver

    lazy_marginal.highs_model = logged_factory
    try:
        outcome, phases = replay(panel, stamps, 5.0, "lazy_hull")
    finally:
        lazy_marginal.highs_model = solver_factory
    print(index, origin, outcome)
    with (HERE / "native_lazy_5s_phases.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(phases[0]))
        writer.writeheader()
        writer.writerows(phases)


if __name__ == "__main__":
    main()
