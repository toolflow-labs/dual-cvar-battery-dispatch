"""Independent LP verification of the breakpoint energy-chain routine."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from convex_chain import load_chain


def reference(powers, values, eta, dt, initial, lo, hi, center, terminal, state):
    h, size = powers.shape
    steps = dt * np.where(powers >= 0., eta * powers, powers / eta)
    # For each stage choose an arbitrary convex combination over its graph.
    # State is constrained through cumulative changes, with terminal distance
    # routed through its own exact epigraph.
    eq = np.zeros((h, h * size + 1))
    accumulator = np.zeros((h, h * size + 1))
    for hour in range(h):
        time_slice = slice(hour * size, (hour+1) * size)
        eq[hour, time_slice] = 1.
        accumulator[hour:, time_slice] = steps[hour]
    terminal_up = accumulator[-1].copy()
    terminal_down = -terminal_up.copy()
    terminal_up[-1] = terminal_down[-1] = -1.
    obj = state @ accumulator
    obj[:-1] += values.ravel()
    obj[-1] = terminal
    spec = linprog(obj, A_eq=eq, b_eq=np.ones(h),
                   A_ub=np.vstack((accumulator, -accumulator, terminal_up, terminal_down)),
                   b_ub=np.r_[np.full(h, hi-initial), np.full(h, initial-lo),
                              center-initial, initial-center],
                   method="highs")
    assert spec.success
    return spec.fun + initial * state.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chain", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(671209)
    kernel, grouped, refine = load_chain(args.chain)
    rows = []
    for index in range(80):
        h = int(rng.integers(2, 14))
        n = int(rng.integers(6, 30))
        rates = np.empty(h)
        result = np.empty(1)
        eta = rng.uniform(.68,.98)
        initial = rng.choice([20., 180., rng.uniform(20.,180.)])
        terminal = rng.uniform(.01, 6.)
        state = rng.uniform(-3., 3.,h)
        powers = np.sort(np.column_stack((np.full(h, -100.), rng.uniform(-100,100,(h,n-3)),
                                         np.zeros(h), np.full(h, 100.))),axis=1)
        # This includes explicitly nonconvex physical score shapes so the
        # general lower hull is tested independently of the dispatch dataset.
        values = rng.uniform(-1e3, 1e3, (h,n))
        status = kernel(h,n,eta,.5,initial,20.,180.,100.,terminal,
                        powers.ctypes.data,values.ctypes.data,state.ctypes.data,
                        result.ctypes.data,rates.ctypes.data)
        assert status == 0, (index,status)
        actual_energy = initial + .5 * np.cumsum(rates)
        assert actual_energy.min() >= 20.-1e-8 and actual_energy.max() <= 180.+1e-8
        physical = np.where(rates >= 0., rates/eta, rates*eta)
        assert np.abs(physical).max() <= 100.+1e-8
        target = reference(powers,values,eta,.5,initial,20.,180.,100.,terminal,state)
        assert abs(result[0]-target) < 1e-7, (index,result[0],target)
        rows.append(dict(fixture=index,horizon=h,knots=n,eta=eta,initial=initial,
                         soc_chain=result[0],independent_lp=target,error=result[0]-target))
    grouped_rows = []
    adaptive_rows = []
    for index in range(60):
        h, n = int(rng.integers(2,13)), int(rng.integers(12,35))
        eta, dt, power = .94,.5,100.
        initial, lo, hi, center, terminal, limit = 100.,20.,180.,100.,.6,70.
        mass = rng.dirichlet(np.ones(n))
        risk = rng.dirichlet(np.ones(n))*3.
        peak = np.ascontiguousarray(rng.dirichlet(np.ones(n*h)).reshape(n,h)*1.5)
        export_scale = rng.uniform(.3,2.,h)
        import_scale = 1.5
        charge = rng.uniform(.1,2.,h)
        discharge = rng.uniform(-.1,2.,h)
        state = rng.uniform(-2.,2.,h)
        net = np.ascontiguousarray(rng.uniform(-170.,170., (n,h)))
        row = np.sort(np.column_stack((np.full(h,-power),np.clip(-net.T,-power,power),
                                       np.clip(limit-net.T,-power,power),np.zeros(h),np.full(h,power))),axis=1)
        coeff_export = export_scale[None,:]*mass[:,None]+dt*risk[:,None]+peak
        coeff_import = import_scale*mass+dt*risk
        values = (np.where(row>=0.,charge[:,None],discharge[:,None])*row
                  + np.einsum("hkn,nh->hk", np.maximum(-net.T[:,None,:]-row[:,:,None],0.),coeff_export)
                  + np.einsum("hkn,n->hk", np.maximum(net.T[:,None,:]+row[:,:,None]-limit,0.),coeff_import))
        target = reference(row,values,eta,dt,initial,lo,hi,center,terminal,state)
        for width in (.5,2.,10.):
            lp = np.empty(1)
            plan = np.empty(h)
            status = grouped(h,n,eta,dt,initial,lo,hi,center,terminal,limit,power,width,
                             net.ctypes.data,mass.ctypes.data,risk.ctypes.data,peak.ctypes.data,
                             export_scale.ctypes.data,import_scale,charge.ctypes.data,discharge.ctypes.data,
                             state.ctypes.data,lp.ctypes.data,plan.ctypes.data)
            assert status == 0, (index,width,status)
            assert lp[0] <= target+2e-8, (index,width,lp[0],target)
            actual_energy = initial+dt*np.cumsum(plan)
            assert np.all(actual_energy>=lo-1e-8) and np.all(actual_energy<=hi+1e-8)
            grouped_rows.append(dict(fixture=index,horizon=h,n=n,bin=width,bound=lp[0],
                                     independent_full_lp=target,loss=target-lp[0]))
        if refine is not None:
            for stage_error in (.00025,.01,.05):
                approximation = np.empty(1)
                plan = np.empty(h)
                status = refine(h,n,eta,dt,initial,lo,hi,center,terminal,limit,power,2.,stage_error,
                                net.ctypes.data,mass.ctypes.data,risk.ctypes.data,peak.ctypes.data,
                                export_scale.ctypes.data,import_scale,charge.ctypes.data,discharge.ctypes.data,
                                state.ctypes.data,approximation.ctypes.data,plan.ctypes.data)
                assert status == 0, (index,stage_error,status)
                gap = target-approximation[0]
                assert -2e-8 <= gap <= stage_error*h+2e-8, (index,stage_error,gap)
                adaptive_rows.append(dict(fixture=index,horizon=h,n=n,stage_error=stage_error,
                                          bound=approximation[0],independent_full_lp=target,
                                          guaranteed_max=h*stage_error,actual_gap=gap))
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if adaptive_rows:
        pd.DataFrame(adaptive_rows).to_csv(args.out.with_name(args.out.stem+"_adaptive.csv"),index=False)
    pd.DataFrame(grouped_rows).to_csv(args.out.with_name(args.out.stem+"_grouped.csv"),index=False)
    pd.DataFrame(rows).to_csv(args.out,index=False)
    print(f"{len(rows)} independent comparisons, maximum absolute objective error "
          f"{max(abs(row['error']) for row in rows):.4g}.")


if __name__ == "__main__":
    main()
