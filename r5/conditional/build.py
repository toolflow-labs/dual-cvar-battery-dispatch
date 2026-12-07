"""Build frozen reference kernels and the conditional extension from source."""

from __future__ import annotations

import argparse
from pathlib import Path
import os
import subprocess


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = {
    "lib_scan.so": ROOT / "next_round/kernel/path_scan.cpp",
    "lib_coordinate.so": ROOT / "next_round/reviewer/coords/support_rows.cpp",
    "lib_chain.so": ROOT / "next_round/reviewer/method/soc_relaxation_adaptive.cpp",
    "lib_morales.so": ROOT / "next_round/reviewer/literature/morales_selector.cpp",
    "conditional_soc.so": HERE / "conditional_soc.cpp",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    for name, source in SOURCES.items():
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-ffp-contract=off",
                        "-fPIC", "-shared", str(source), "-o", str(args.out / name)], check=True)


if __name__ == "__main__":
    main()
