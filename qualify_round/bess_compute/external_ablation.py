"""Four-comparator replay on date/slot-fixed independent UMass panels."""

from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'bess_external'
sys.path.insert(0, str(SOURCE))
from compare_external import Call, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE/'qualification/external_strong_small.csv')
    parser.add_argument('--limit-kw', type=float, default=7.068)
    parser.add_argument('--budget', type=float, default=1.25)
    args = parser.parse_args()
    methods = ('matrix_screen', 'matrix_adaptive', 'hull_full', 'path_hull')
    rows = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for site in ('f', 'c'):
        with np.load(SOURCE/f'umass_{site}.npz', allow_pickle=False) as data:
            for day in range(12):
                for slot in (10, 26, 35):
                    case = Call(site, day, slot, 50. * args.limit_kw, args.budget, 100.)
                    rows.extend(evaluate((case, data['c4'][day, slot], data['target'][day, slot], methods)))
                pd.DataFrame(rows).to_csv(args.out, index=False)
                print(site, day, 'passed through all comparators', flush=True)


if __name__ == '__main__':
    main()
