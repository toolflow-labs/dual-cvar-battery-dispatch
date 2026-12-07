"""External closed-loop sensitivity with a common simulated compute deadline/fallback.

The telemetry is historical UMass net load. No deadline or actuator latency is
observed. A simulated deadline miss executes the same feasible shifted-plan
policy in both arms, rather than using a candidate measured late.
"""

from __future__ import annotations
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from cut_dispatch import (
    CVAR_WEIGHT, DT, ETA, EXPECTED_LOSS_WEIGHT, EXPORT_PRICE, PEAK_STEPS, PEAK_WEIGHT,
    POWER, TERMINAL_WEIGHT, THROUGHPUT_WEIGHT, Window, canonical_plan, extensive_solve, tail_weights,
)
from path_dispatch import block_solver

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'bess_external'


def improve_first(window, plan):
    """Keep the shifted suffix, adjust the first action for the full original risk."""
    old = ETA * plan[0, 0] - plan[0, 1] / ETA
    low = max(-POWER / ETA, old + (.1 * window.capacity - plan[:, 2].min()) / DT)
    high = min(POWER * ETA, old + (.9 * window.capacity - plan[:, 2].max()) / DT)
    if high - low <= 1e-8:
        return plan
    metered = window.net[:, 1:] + plan[1:, 0] - plan[1:, 1]
    other_export = np.maximum(-metered, 0.)
    other = DT * (other_export + np.maximum(metered - window.limit, 0.)).sum(axis=1)
    early = other_export[:, :PEAK_STEPS - 1]
    carry_peak = early.max(axis=1) if early.shape[1] else np.zeros(len(window.net))
    current = window.net[:, 0]

    def objective(rate):
        power = rate / ETA if rate >= 0 else rate * ETA
        receipt = current + power
        export = np.maximum(-receipt, 0.)
        loss = DT * (export + np.maximum(receipt-window.limit, 0.))
        trade = DT * (np.maximum(receipt, 0.) * window.prices[0] - export * EXPORT_PRICE).mean()
        total_risk = loss + other
        peak_risk = np.maximum(export, carry_peak)
        terminal = TERMINAL_WEIGHT * abs(plan[-1, 2] + DT*(rate-old) - window.capacity*.5)
        return (trade + DT * THROUGHPUT_WEIGHT * abs(power) + terminal
                + EXPECTED_LOSS_WEIGHT * loss.mean()
                + CVAR_WEIGHT * (tail_weights(total_risk) @ total_risk)
                + PEAK_WEIGHT * (tail_weights(peak_risk) @ peak_risk))

    # On either sign branch a line search minimizes the convex objective in one scalar.
    chosen = old
    score = objective(chosen)
    for a, b in ((low, min(0., high)), (max(0., low), high)):
        if b < a:
            continue
        ends = (a,b)
        for _ in range(26):
            left, right = a+(b-a)/3., b-(b-a)/3.
            if objective(left) < objective(right):
                b = right
            else:
                a = left
        for point in (*ends, (a+b)/2.):
            candidate = objective(point)
            if candidate < score:
                score, chosen = candidate, point
    improved = plan.copy()
    improved[0, 0] = max(chosen,0.) / ETA
    improved[0, 1] = ETA * max(-chosen,0.)
    improved[:, 2] += DT*(chosen-old)
    assert improved[:, 2].min() >= .1 * window.capacity - 2e-6
    assert improved[:, 2].max() <= .9 * window.capacity + 2e-6
    return improved


def simulate(days, budgets, require_cert, site, fast_fallback=False, coordinate=False):
    with np.load(SOURCE/f'umass_{site}.npz', allow_pickle=False) as data:
        scale = float(data['scale'])
        actual, target, forecasts, dates = (data[k] for k in ('actual', 'target', 'c4', 'date'))
    methods = ('matrix_adaptive', 'path_hull')
    for budget in budgets:
        for day in days:
            states = dict.fromkeys(methods, 100.)
            outstanding = dict.fromkeys(methods, None)
            for step, n in enumerate(actual[day]):
                pivot = (day + step) % 2
                for method in methods[pivot:] + methods[:pivot]:
                    started = perf_counter()
                    initial = states[method]
                    window = Window.make(forecasts[day, step], target[day, step], initial)
                    fallback = canonical_plan(window, outstanding[method])
                    if fast_fallback:
                        ref_time = perf_counter()
                        single_path = np.median(window.net, axis=0, keepdims=True)
                        easy = Window(single_path, window.prices, initial, window.capacity,
                                      window.limit, (single_path < 0).any(axis=0))
                        fast = extensive_solve(easy, budget=min(.03, budget/4.), hint=fallback,
                                               method='matrix_adaptive', start=ref_time)
                        if fast.elapsed <= min(.03, budget/4.) and (
                                window.base_cost(fast.plan) < window.base_cost(fallback)):
                            fallback = fast.plan
                    if coordinate:
                        fallback = improve_first(window, fallback)
                    if method == 'path_hull':
                        result = block_solver(window, method=method, budget=budget, start=started, hint=fallback)
                    else:
                        result = extensive_solve(window, method=method, budget=budget, start=started, hint=fallback)
                    elapsed = perf_counter() - started
                    release = elapsed <= budget and (not require_cert or result.tight)
                    chosen = result.plan if release else fallback
                    states[method] = chosen[0, 2]
                    outstanding[method] = np.vstack([chosen[1:], [0, 0, chosen[-1, 2]]])
                    charge, discharge, _ = chosen[0]
                    pcc = (n + charge - discharge) / scale
                    tariffs = window.prices[0]
                    yield dict(site=site, day=day, date=str(dates[day]), step=step, method=method, budget=budget,
                               require_cert=require_cert, fast_fallback=fast_fallback, coordinated_first_action=coordinate, elapsed_s=elapsed,
                               timely=elapsed <= budget,
                               certified=result.tight, fresh_applied=release, state_kwh=initial/scale,
                               next_kwh=states[method]/scale, actual_pcc_kw=pcc, charge_kw=charge/scale,
                               discharge_kw=discharge/scale, half_hour_throughput_kwh=DT*(charge+discharge)/scale,
                               trading_cost=DT*(tariffs*max(pcc,0.)-EXPORT_PRICE*max(-pcc,0.)),
                               purchased_kwh=DT*max(pcc,0.), sold_kwh=DT*max(-pcc,0.),
                               import_overflow_kwh=DT*max(0.,pcc-window.limit/scale))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--site', choices=('c','f'), default='f')
    parser.add_argument('--days', nargs='+', type=int, default=[1,4,8])
    parser.add_argument('--budget', type=float, nargs='+', default=[.25])
    parser.add_argument('--without-certificate', action='store_true')
    parser.add_argument('--fast-fallback', action='store_true')
    parser.add_argument('--first-action-fallback', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    opts=parser.parse_args()
    opts.out.parent.mkdir(parents=True, exist_ok=True)
    records=[]
    for row in simulate(opts.days,opts.budget,not opts.without_certificate,opts.site, opts.fast_fallback, opts.first_action_fallback):
        records.append(row)
        if row['step']==47:
            pd.DataFrame(records).to_csv(opts.out,index=False)
            print(row['site'],row['budget'],row['day'],row['method'],flush=True)
    data=pd.DataFrame(records)
    data.to_csv(opts.out,index=False)
    reported=[]
    for (site,day,method,budget), group in data.groupby(['site','day','method','budget']):
        assert len(group)==48
        end=group.next_kwh.iloc[-1]
        start=group.state_kwh.iloc[0]
        reported.append(dict(site=site,day=day,method=method,budget=budget,
                             applied=group.fresh_applied.sum(), certified=group.certified.sum(),
                             timely=group.timely.sum(), trading_cost=group.trading_cost.sum(),
                             purchased_kwh=group.purchased_kwh.sum(), end_kwh=end,
                             purchased_equal_end_proxy_kwh=group.purchased_kwh.sum()-ETA*(end-start),
                             exported_kwh=group.sold_kwh.sum(), purchased_excess_kwh=group.import_overflow_kwh.sum(),
                             max_export_kw=max(0.,-group.actual_pcc_kw.min())))
    summary=pd.DataFrame(reported)
    summary.to_csv(opts.out.with_name(opts.out.stem+'_daily.csv'),index=False)
    print(summary.round(4).to_string(index=False))


if __name__=='__main__':
    main()
