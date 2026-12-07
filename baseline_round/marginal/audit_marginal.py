"""Check all new exact epigraph formulations against an explicit binary MILP."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "peak"), str(HERE.parent / "benders")]

from audit_exact_benders import Window, frozen_cases, native_milp, physical_score
import compact_peak
import isolate_marginal
import expected_cuts
from cut_dispatch import Oracle

methods = {
    "benders_direct_expectation": isolate_marginal.ordinary_benders,
    "benders_full_marginal": isolate_marginal.compiled_benders,
    "benders_expected_cuts": expected_cuts.ordinary_cost_cuts,
    "compact_peak": compact_peak.compare,
}

if __name__ == "__main__":
    records = []
    seen = set()
    max_stage_error = 0.
    rng = np.random.default_rng(1833)
    for panel, (site, origin, net, times, limit) in frozen_cases():
        key = (panel, site, len(net))
        if key in seen:
            continue
        seen.add(key)
        for horizon, count, energy in ((8, 17, 20.001), (12, 29, 179.999)):
            window = Window.make(net[:count, :horizon], times[:horizon], energy, limit=limit)
            reference = native_milp(window)
            oracle = Oracle(window, grouped=True)
            checker = expected_cuts.ExpectedCostCuts(window, None)
            for sample in range(20):
                x = window.encode(window.idle())
                state = x.reshape(-1, 5)
                state[:, 0] = rng.uniform(-85, 85, horizon)
                state[:, 1] = rng.uniform(-100, 100, horizon)
                state[:, 4] = rng.uniform(0, 1, horizon)
                for calculated, stored in zip(checker.stage_supports(x), oracle.evaluate(x), strict=True):
                    err = np.max(np.abs(calculated - stored[:checker.expected_terms]))
                    max_stage_error = max(max_stage_error, err)
                    np.testing.assert_allclose(calculated, stored[:checker.expected_terms],
                                               atol=5e-9, rtol=1e-11)
            for name, solve in methods.items():
                result = solve(window, budget=3.)
                upper = physical_score(window, result.plan)
                np.testing.assert_allclose(upper, result.objective, atol=3e-7, rtol=0.)
                assert result.bound <= reference.fun + 1e-5
                assert reference.fun <= upper + 1e-5
                assert result.tight
                records.append(dict(panel=panel, site=site, origin=origin, source_paths=len(net),
                                    horizon=horizon, paths=count, initial=energy, method=name,
                                    reference=reference.fun, lower=result.bound, upper=upper))
    assert len(records) == 48
    pd.DataFrame(records).to_csv(HERE / "short_window_audit.csv", index=False)
    print(f"Audited {len(records)} model-window pairs against independent MILPs.")
    print(f"Maximum grouped expected-cut point error over 240 samples: {max_stage_error:.3e}")
