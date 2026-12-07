"""Use the simultaneous Benders pair once and retain the other strong arms."""

from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

exact = pd.read_csv(ROOT / "timing/exact_common.csv")
pair = pd.read_csv(ROOT / "benders/paired_benders.csv")
assert len(exact) == 414
assert len(pair) == 276
merged = pd.concat([exact[exact.method.ne("lazy_hull")], pair], ignore_index=True)
merged.to_csv(HERE / "exact_arms.csv", index=False)
