"""Condition frozen C4 trajectories using information available before dispatch."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import pandas as pd

HALF_HOUR = pd.Timedelta(minutes=30)
METHODS = ('c4', 'recent_bias', 'analog_mixture', 'conditional_transport')
QUANTILES = (0.10, 0.20, 0.50, 0.90)


def seed(timestamp, tag=2026):
    value = f'{tag}|{pd.Timestamp(timestamp).isoformat()}'
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], 'big')


def clock_slot(origin):
    return 2 * origin.hour + origin.minute // 30


def context(points, origins, recent_error, net):
    # A target slot stamped t is observed when it ends at t + 30 min.
    # At decision origin + 30 min the latest available target is origin itself.
    previous = [origins - j * HALF_HOUR for j in range(3)]
    past_err = np.column_stack([recent_error.reindex(times).to_numpy(float) for times in previous])
    past_net = np.column_stack([net.reindex(times).to_numpy(float) for times in previous])
    return np.column_stack((past_err[:, 0], past_err.mean(axis=1), past_net.mean(axis=1),
                            past_net[:, 0] - past_net[:, -1], points[:, 0], points[:, 3] - points[:, 0]))


class ScenarioTransport:
    def __init__(self, forecast_root, stage_root, measurement_lag_steps=0):
        paths = pd.read_parquet(stage_root/'calibration/residual_paths.parquet').sort_index()
        self.origins = pd.DatetimeIndex(paths.index)
        self.errors = paths.to_numpy(float)
        self.source_lookup = pd.Series(np.arange(len(paths)), index=self.origins)
        cal = pd.read_parquet(stage_root/'predictions/calibration/main_point_long.parquet',
                              columns=['origin_timestamp','target_timestamp','horizon_step','y_pred','y_true'])
        test = pd.read_parquet(forecast_root/'predictions/final_test_point_forecast.parquet',
                               columns=list(cal.columns))
        test = test.sort_values(['origin_timestamp','horizon_step'])
        self.test_origins = pd.DatetimeIndex(test.origin_timestamp.unique())
        self.points = test.y_pred.to_numpy(float).reshape(-1, 48)
        self.truth1 = test.y_true.to_numpy(float).reshape(-1,48)[:,0]
        self.test_lookup = pd.Series(np.arange(len(self.points)), index=self.test_origins)
        assert np.array_equal(test.horizon_step.to_numpy(), np.tile(np.arange(1, 49), len(self.points)))
        assert np.isfinite(self.points).all() and np.isfinite(self.truth1).all()
        assert self.origins.max() + 49*HALF_HOUR <= self.test_origins.min()+HALF_HOUR
        net = pd.read_parquet(forecast_root/'data/canonical_site2.parquet', columns=['net_kw']).net_kw
        truths = pd.concat([cal[cal.horizon_step.eq(1)], test[test.horizon_step.eq(1)]]).set_index('target_timestamp')
        err1 = truths.y_true-truths.y_pred
        assert err1.index.is_unique
        point_cal = cal.pivot(index='origin_timestamp', columns='horizon_step', values='y_pred').reindex(self.origins)
        delay = measurement_lag_steps * HALF_HOUR
        self.training_features = context(point_cal.to_numpy(float), self.origins-delay, err1, net)
        self.live_features = context(self.points, self.test_origins-delay, err1, net)
        radii = pd.read_csv(stage_root/'calibration/hcp_radii.csv')
        radius = radii.loc[np.isclose(radii.coverage,0.9)].sort_values('horizon_step').radius_kw.to_numpy()
        assert radius.shape == (48,)
        self.pools, self.scales = [], []
        cal_slot, live_slot = clock_slot(self.origins), clock_slot(self.test_origins)
        self.standard_train = np.zeros_like(self.training_features)
        self.standard_live = np.zeros_like(self.live_features)
        within_clock_error = np.zeros_like(self.errors)
        for hour in range(48):
            pool = np.flatnonzero(cal_slot == hour)
            if len(pool) < 60:
                pool = np.arange(len(self.errors))
            sample = self.errors[pool]
            rank = math.ceil((len(pool)+1)*0.9)-1
            radial = np.partition(np.abs(sample), rank, axis=0)[rank]
            assert radial.min() > 0
            self.pools.append(pool)
            self.scales.append(radius/radial)
            vectors = self.training_features[pool]
            finite = np.isfinite(vectors).all(axis=1)
            assert finite.sum() >= 40
            center = vectors[finite].mean(axis=0)
            spread = np.maximum(vectors[finite].std(axis=0), 0.5)
            is_train, is_live = cal_slot == hour, live_slot == hour
            self.standard_train[is_train] = (self.training_features[is_train]-center)/spread
            self.standard_live[is_live] = (self.live_features[is_live]-center)/spread
            within_clock_error[is_train] = self.errors[is_train]-sample[finite].mean(axis=0)
        good = np.isfinite(self.standard_train).all(axis=1)
        x = self.standard_train[good].clip(-3,3)
        # A ridge fit is locked on calibration alone. Clock means are unchanged.
        self.coeff = np.linalg.solve(x.T@x + 100*np.eye(x.shape[1]), x.T@within_clock_error[good])
        self.training_signal = np.nan_to_num(self.standard_train, nan=0).clip(-3,3)@self.coeff
        self.live_signal = np.nan_to_num(self.standard_live, nan=0).clip(-3,3)@self.coeff
        self.ok_live = np.isfinite(self.live_features).all(axis=1)
        self.shift_limit = np.quantile(np.abs(self.errors[:,0]),0.95)
        self.taper = np.exp(-np.arange(48)/8)
        published = pd.read_parquet(stage_root/'scenarios/selected_weeks/scenario_long.parquet',
                                    columns=['source_calibration_origin','origin_timestamp','scenario_id','horizon_step'])
        published = published[published.horizon_step.eq(1)].sort_values('scenario_id')
        self.published = {origin:self.source_lookup.loc[values.source_calibration_origin].to_numpy(int)
                          for origin,values in published.groupby('origin_timestamp')}
        self.times = self.test_origins.to_numpy()[:,None] + np.arange(1,49)*np.timedelta64(30,'m')

    def scenarios(self, i, horizons=48):
        origin = self.test_origins[i]
        hour = clock_slot(origin)
        pool, scale = self.pools[hour], self.scales[hour][:horizons]
        source = self.published.get(origin)
        if source is None:
            source = pool[np.random.default_rng(seed(origin)).integers(len(pool), size=100)]
        point = self.points[i,:horizons]
        base = point + self.errors[source,:horizons]*scale
        if not self.ok_live[i]:
            return {name:base for name in METHODS}
        feature = self.live_features[i]
        bias = np.clip(0.5*(feature[0]+feature[1]),-self.shift_limit,self.shift_limit)
        simple = base + bias*self.taper[:horizons]
        viable = pool[np.isfinite(self.standard_train[pool]).all(axis=1)]
        deviation = self.standard_train[viable].clip(-3,3)-self.standard_live[i].clip(-3,3)
        nearest = viable[np.argsort((deviation**2).sum(axis=1), kind='stable')[:30]]
        analog_source = nearest[np.random.default_rng(seed(origin,2027)).integers(len(nearest),size=50)]
        analog = np.vstack((base[:50], point + self.errors[analog_source,:horizons]*scale))
        signal_shift = (self.live_signal[i,:horizons]-self.training_signal[source,:horizons])
        transported = base + scale*signal_shift*self.taper[:horizons]
        return dict(c4=base,recent_bias=simple,analog_mixture=analog,conditional_transport=transported)

    def verify(self, frozen):
        with np.load(frozen, allow_pickle=False) as d:
            ids = self.test_lookup.loc[d['origin_time']].to_numpy(int)
            for i, scen, actual in zip(ids,d['scenario_kw'],d['actual_kw'],strict=True):
                assert np.allclose(scen,self.scenarios(i)['c4'],rtol=0,atol=1e-8)
                assert abs(actual-self.truth1[i]) < 1e-5
        print(f'C4 validation passed at {len(ids)} frozen origins.',flush=True)


def forecast_diagnostics(model, output):
    entries = []
    for i, origin in enumerate(model.test_origins):
        target = origin + HALF_HOUR
        actual = model.truth1[i]
        scenarios = model.scenarios(i,horizons=1)
        for variant,values in scenarios.items():
            q = np.quantile(values,QUANTILES,method='inverted_cdf')
            rec = dict(timestamp=target, variant=variant, eligible=model.ok_live[i],actual_net_kw=actual,
                       evening=17 <= target.hour < 21, pv_hours=9 <= target.hour < 16,
                       abs_error=abs(actual-q[2]), probability_reverse=(values<0).mean())
            rec['reverse_brier']=(rec['probability_reverse']-int(actual<0))**2
            for quantile,z in zip(QUANTILES,q,strict=True):
                label = f'{int(quantile*100):02d}'
                error = actual-z
                rec[f'q{label}_miss']=int(error<0)
                rec[f'q{label}_loss']=max(error*quantile,error*(quantile-1))
            entries.append(rec)
        if i and i%6000==0:
            print(f'Scored {i} annual forecast origins.',flush=True)
    frame=pd.DataFrame(entries)
    frame.to_csv(output/'forecast_scores.csv.gz',index=False)
    usable=frame[frame.eligible]
    cols = ['abs_error','reverse_brier','q10_miss','q10_loss','q20_miss','q20_loss','q90_miss','q90_loss']
    result=[]
    for label, subset in [('all',usable),('evening',usable[usable.evening]),('pv_hours',usable[usable.pv_hours])]:
        table = subset.groupby('variant')[cols].mean().reset_index()
        table['time_band']=label
        table['origins']=len(subset)//len(METHODS)
        result.append(table)
    report=pd.concat(result,ignore_index=True)
    report.to_csv(output/'forecast_summary.csv',index=False)
    print(report.to_string(index=False,float_format=lambda v:f'{v:.4f}'),flush=True)


def prepare_cases(model, fixture, output):
    with np.load(fixture,allow_pickle=False) as prior:
        ids=model.test_lookup.loc[prior['origin_time']].to_numpy(int)
        scenario={name:[] for name in METHODS}
        for i in ids:
            for name, values in model.scenarios(i).items():
                scenario[name].append(values)
        arrays={key:prior[key] for key in ('target_time','origin_time','actual_kw','point_kw')}
        np.savez_compressed(output, **arrays,**{key:np.asarray(value) for key,value in scenario.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--forecast',type=Path,required=True)
    parser.add_argument('--stage5',type=Path,required=True)
    parser.add_argument('--event-fixture',type=Path,required=True)
    parser.add_argument('--day-fixture',type=Path,required=True)
    parser.add_argument('--continuous-fixture',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--measurement-lag-steps',type=int,choices=(0,1),default=0)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    model=ScenarioTransport(args.forecast,args.stage5,args.measurement_lag_steps)
    model.verify(args.event_fixture)
    model.verify(args.day_fixture)
    prepare_cases(model,args.event_fixture,args.output/'annual_event_scenarios.npz')
    prepare_cases(model,args.day_fixture,args.output/'archived_day_scenarios.npz')
    if args.continuous_fixture is not None:
        model.verify(args.continuous_fixture)
        prepare_cases(model,args.continuous_fixture,args.output/'continuous_scenarios.npz')
    forecast_diagnostics(model,args.output)
