"""Symmetric import/export perspective strengthening of the battery master."""

from __future__ import annotations

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "baseline_round/risk_redesign"))
from structured_cvar import AGG_PREFIX, TailEnvelope, exact_benders, synergy, weighted_tail

import prefix_direct
from cut_dispatch import DT, ETA, LOSS, PEAK_STEPS, POWER
from prefix_direct import PrefixStagePool

METHOD = "mirrored_import_export_perspective"


class MirroredStagePool(PrefixStagePool):
    """Compute both disjunctive import suffixes without scanning the scenarios."""

    def __init__(self, window, lp):
        super().__init__(window, lp)
        self.maximum_rank = np.vstack((self.maximum_rank,
                                       np.where(window.mode, self.paths, 0)))

    def ranks(self, offset, coefficient):
        lower = np.zeros_like(self.maximum_rank)
        upper = self.maximum_rank.copy()
        for _ in range(self.iterations):
            test = lower < upper
            middle = (lower + upper) // 2
            probe = self.net[self.stage, np.minimum(middle, self.paths - 1)]
            increase = offset - coefficient * probe
            take = increase > 0.
            take[2:] = increase[2:] >= 0.
            lower = np.where(test & take, middle + 1, lower)
            upper = np.where(test & ~take, middle, upper)
        return lower

    def supports(self, points):
        rate, power, mode = points.T
        use_mode = self.window.mode
        limit = self.window.limit
        charge = (power - ETA * rate) / LOSS
        discharge = (ETA**2 * power - ETA * rate) / LOSS
        beta = np.clip(mode, 0., 1.)
        ranks = self.ranks(
            np.stack((np.where(use_mode, -charge, -ETA * rate), discharge,
                      np.where(use_mode, limit * beta - charge, limit - power),
                      limit * (1. - beta) + discharge)),
            np.stack((np.where(use_mode, beta, 1.), 1. - beta,
                      np.where(use_mode, beta, 1.), 1. - beta)),
        )
        ranks[1] = np.maximum(ranks[1], self.negative)
        export_q, discharge_q, import_q, discharge_import_q = ranks / self.paths
        export_n, discharge_n, import_n, discharge_import_n = self.moment[self.stage, ranks]
        import_q = 1. - import_q
        discharge_import_q = np.where(use_mode, 1. - discharge_import_q, 0.)
        import_delta = self.moment[:, -1] - import_n - limit * import_q
        discharge_delta = np.where(use_mode, self.moment[:, -1] - discharge_import_n
                                   - limit * discharge_import_q, 0.)
        export = self.export_weight[:, None] * np.column_stack((
            np.where(use_mode, 0., -export_n),
            np.where(use_mode, ETA / LOSS, -ETA) * export_q,
            -np.where(use_mode, export_q / LOSS, 0.),
            -np.where(use_mode, export_n, 0.),
        ))
        discharge_branch = self.export_weight[:, None] * np.column_stack((
            -discharge_n, -ETA / LOSS * discharge_q,
            ETA**2 / LOSS * discharge_q, discharge_n,
        ))
        imports = self.import_weight * np.column_stack((
            np.where(use_mode, discharge_delta, import_delta),
            ETA / LOSS * (discharge_import_q - np.where(use_mode, import_q, 0.)),
            np.where(use_mode, import_q / LOSS, import_q) - ETA**2 / LOSS * discharge_import_q,
            np.where(use_mode, import_delta - discharge_delta, 0.),
        ))
        return export + discharge_branch + imports


class MirroredTailEnvelope(TailEnvelope):
    """Use the matched import perspective in original-path energy CVaR."""

    def evaluate(self, values):
        rate, power, _, _, mode = values[:5 * self.window.h].reshape(self.window.h, 5).T
        net = self.net
        use_mode = self.window.mode
        charge = (power - ETA * rate) / LOSS
        discharge = (ETA**2 * power - ETA * rate) / LOSS
        raw_reverse = -net - np.where(use_mode, power, ETA * rate)
        reverse_mode = discharge + net * (mode - 1.)
        reverse_mode[:, ~use_mode] = -np.inf
        reverse_mode[net >= POWER] = -np.inf
        reverse = np.maximum(0., np.maximum(raw_reverse, reverse_mode))
        choose_reverse_mode = reverse_mode > np.maximum(0., raw_reverse)
        choose_reverse_direct = (raw_reverse > 0.) & ~choose_reverse_mode

        shift = net - self.window.limit
        raw_import = shift + power
        import_mode = charge + shift * mode
        import_mode[:, ~use_mode] = -np.inf
        imports = np.maximum(0., np.maximum(raw_import, import_mode))
        choose_import_mode = import_mode > np.maximum(0., raw_import)
        choose_import_direct = (raw_import > 0.) & ~choose_import_mode

        lead = reverse[:, :PEAK_STEPS]
        peak_position = lead.argmax(axis=1)
        total = DT * (reverse + imports).sum(axis=1)
        peak = lead[np.arange(len(net)), peak_position]
        losses = np.stack((total, peak))
        data = (losses, peak_position, choose_reverse_direct, choose_reverse_mode,
                choose_import_direct, choose_import_mode)
        return data, [weighted_tail(loss, self.mass) for loss in losses]

    def gradients(self, metric, selected, data):
        base = super().gradients(metric, selected, data[:5])
        if metric == 1:
            return base
        imported = data[5][selected]
        v = self.net[selected] - self.window.limit
        base[..., 0] -= DT * ETA / LOSS * imported
        base[..., 1] += DT / LOSS * imported
        base[..., 2] += DT * v * imported
        return base


def solve(window, *, budget, start=None, method=METHOD):
    if method == AGG_PREFIX:
        return synergy(window, budget=budget, start=start, method=method)
    if method != METHOD:
        raise ValueError(f"Unknown method: {method}")
    with (patch.object(prefix_direct, "PrefixStagePool", MirroredStagePool),
          patch.object(exact_benders, "PathRecourse", MirroredTailEnvelope)):
        return prefix_direct.solve(window, budget=budget, start=start)
