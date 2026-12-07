"""Early complementary master supports without restricting the certified domain."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline_round/risk_redesign"))
from structured_cvar import AGG_PREFIX, TailEnvelope, exact_benders, synergy

import prefix_direct
from cut_dispatch import ETA, POWER

MIDPOINT = "early_midpoint_probe"
PHYSICAL = "early_physical_probe"
CENTERED = "early_forecast_support"
COMBINED = "condensed_forecast_support"


def seed_points(window):
    """Probe independent export and import coverage patterns at each stage."""
    q05, q95 = np.quantile(window.net, [.05, .95], axis=0)
    toward_export = np.clip(-q05, -POWER, POWER)
    toward_import = np.clip(window.limit - q95, -POWER, POWER)
    for power in (toward_export, toward_import):
        # Supporting cuts are globally valid even if these probe trajectories
        # lie outside SOC bounds. Unlike incumbent candidates, they are unused
        # as schedule or risk certificates.
        yield np.column_stack((np.maximum(power, 0.),
                               np.maximum(-power, 0.), np.full(window.h, window.initial)))


class ProbeCoordinator(TailEnvelope):
    """Add a few cuts from an SOC-feasible central or rounded schedule."""

    def __init__(self, *args, margin, method, **kwargs):
        super().__init__(*args, **kwargs)
        self.probe_calls = 0
        self.previous = None
        self.margin = margin
        self.method = method

    def add_probe(self, solver, values):
        margin = self.margin.separate(solver, values)
        risk = super().separate(solver, values, promote=False)
        return margin + risk

    def separate(self, solver, values, *, promote=True):
        cuts = super().separate(solver, values, promote=promote)
        h = self.window.h
        source = values[:5 * h]
        if not promote:
            self.previous = source.copy()
            if self.method == CENTERED:
                for plan in seed_points(self.window):
                    seed = np.r_[self.window.encode(plan), np.zeros(solver.getNumCol() - 5 * h)]
                    cuts += self.add_probe(solver, seed)
            return cuts
        if self.method == CENTERED or self.probe_calls >= 4 or cuts == 0:
            return cuts
        if self.method == MIDPOINT:
            probe = .65 * source + .35 * self.previous
        else:
            decoded = self.window.decode(values)
            probe = self.window.encode(decoded)
        self.previous = source.copy()
        self.probe_calls += 1
        if np.max(np.abs(probe.reshape(h, 5)[:, [0, 1, 4]]
                         - source.reshape(h, 5)[:, [0, 1, 4]])) > 1e-6:
            probe = np.r_[probe, np.zeros(solver.getNumCol() - 5 * h)]
            cuts += self.add_probe(solver, probe)
        return cuts


def solve(window, *, budget, start=None, method=AGG_PREFIX):
    if method == COMBINED:
        from condensed_master import condensed_soc

        with patch.object(exact_benders, "add_soc_bounds", condensed_soc):
            return solve(window, budget=budget, start=start, method=CENTERED)
    if method == AGG_PREFIX:
        return synergy(window, budget=budget, start=start, method=method)
    if method not in (MIDPOINT, PHYSICAL, CENTERED):
        raise ValueError(f"Unknown technique: {method}")
    margin = None
    stage_pool = prefix_direct.PrefixStagePool

    def remember(window, lp):
        nonlocal margin
        margin = stage_pool(window, lp)
        return margin

    def coordinator(*args, **kwa):
        return ProbeCoordinator(*args, **kwa, margin=margin, method=method)

    with (patch.object(prefix_direct, "PrefixStagePool", remember),
          patch.object(exact_benders, "PathRecourse", coordinator)):
        return prefix_direct.solve(window, budget=budget, start=start)
