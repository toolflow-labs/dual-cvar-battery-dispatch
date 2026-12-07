"""Audit Benders against an independent explicit charge/discharge short MILP."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from common_panel import frozen_cases
import exact_benders

from cut_dispatch import Window
from scenario_scale import physical_score

# The reusable audit module reads its argument schema on import.
with patch.object(sys, "argv", ["audit_fallback.py", "--out", str(HERE / "audit.csv")]):
    from audit_fallback import native_milp


if __name__ == "__main__":
    rows = []
    seen = set()
    for panel, (site, origin, paths, targets, limit) in frozen_cases():
        group = (panel, site, len(paths))
        if group in seen:
            continue
        seen.add(group)
        for horizon, count, initial in [(8, 17, 20.001), (12, 29, 179.999)]:
            window = Window.make(paths[:count, :horizon], targets[:horizon], initial, limit=limit)
            original = native_milp(window)
            for metric in ("benders", "benders_primal_dual"):
                benchmark = exact_benders.solve(window, budget=3., method=metric)
                scored = physical_score(window, benchmark.plan)
                np.testing.assert_allclose(scored, benchmark.objective, atol=1e-7, rtol=0.)
                assert benchmark.bound <= original.fun + 1e-5
                assert scored >= original.fun - 1e-5
                assert benchmark.tight
                rows.append({
                    "panel": panel, "method": metric, "site": site, "origin": origin, "source_paths": len(paths),
                    "horizon": horizon, "paths": count, "initial": initial,
                    "independent_optimum": original.fun, "independent_bound": original.mip_dual_bound,
                    "benders_upper": scored, "benders_lower": benchmark.bound,
                    "elapsed_s": benchmark.elapsed, "iterations": benchmark.calls,
                })
    pd.DataFrame(rows).to_csv(HERE / "audit.csv", index=False)
    print(f"{len(rows)} independent integer formulations audited")
