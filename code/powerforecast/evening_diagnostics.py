"""Read-only evening diagnostics and frozen-model actual-power substitutions."""
from pathlib import Path
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from .config import ROOT,DATA

SOURCE=ROOT/'reports/market_regimes_extended'
OUT=ROOT/'reports/evening_diagnostics'
MODELS=['physical_ols_asinh','physical_ridge_asinh','physical_lightgbm','physical_MLP','physical_LSTM']


def add_ramps(frame):
    f=frame.sort_values('delivery_start_utc').copy()
    for lag in [1,3]:
        previous=f.groupby('issue_at_utc').shift(lag)
        valid=(f.delivery_start_utc-previous.delivery_start_utc).eq(pd.Timedelta(hours=lag))
        f[f'net_ramp_{lag}h_gw']=((f.forecast_net_load_mw-previous.forecast_net_load_mw)/1000).where(valid)
        f[f'solar_drop_{lag}h_gw']=((previous.forecast_solar_mw-f.forecast_solar_mw)/1000).where(valid)
    return f


def thresholds(training):
    return {'high_load_mw':float(training.forecast_load_mw.quantile(.75)),
      'low_buffer_gw':float(training.supply_buffer_gw.quantile(.25)),
      'fast_net_ramp_gw':float(training.loc[training.net_ramp_3h_gw.gt(0),'net_ramp_3h_gw'].quantile(.75)),
      'fast_solar_drop_gw':float(training.loc[training.solar_drop_3h_gw.gt(0),'solar_drop_3h_gw'].quantile(.75))}


def score(g):
    e=g.prediction-g.actual
    return {'n':len(g),'mae':float(e.abs().mean()),'rmse':float(np.sqrt(np.square(e).mean())),
       'bias':float(e.mean()),'underprediction_rate':float(e.lt(0).mean()),
       'actual_mean':float(g.actual.mean()),'prediction_mean':float(g.prediction.mean()),
       'absolute_error_sum':float(e.abs().sum())}


def summarize(frame,keys):
    rows=[]
    for key,g in frame.groupby(keys,observed=True,dropna=False):
        if not isinstance(key,tuple):key=(key,)
        rows.append(dict(zip(keys,key))|score(g))
    return pd.DataFrame(rows)


def scenario_masks(f):
    high=f.high_load;low=f.low_buffer;fast=f.fast_ramp
    return {'all':np.ones(len(f),bool),'16:00-22:59':f.hour_start.between(16,22),
       '20:00-21:59':f.hour_start.isin([20,21]),'other_hours':~f.hour_start.isin([20,21]),
       'high_load_roomy':high&~low,'high_load_low_buffer':high&low,
       'normal_load_low_buffer':~high&low,'normal_load_roomy':~high&~low,
       'fast_ramp':fast,'fast_ramp_low_buffer':fast&low,'fast_solar_drop':f.fast_solar_drop,
       'buffer_below_5':f.supply_buffer_gw.lt(5),
       'price_above_100':f.actual.gt(100),'price_above_200':f.actual.gt(200),
       'price_0_to_100':f.actual.between(0,100),'price_negative':f.actual.lt(0)}


def actual_power_frame(frame,components):
    f=frame.copy()
    for name in components:f['forecast_'+name+'_mw']=f['actual_'+name+'_mw']
    f['forecast_net_load_mw']=f.forecast_load_mw-f.forecast_wind_mw-f.forecast_solar_mw
    f['supply_buffer_gw']=(f.dispatchable_capacity_mw-f.forecast_net_load_mw)/1000
    supply=f.dispatchable_capacity_mw+f.forecast_wind_mw+f.forecast_solar_mw
    f['supply_buffer_fraction']=(supply-f.forecast_load_mw)/supply
    f['buffer_below_5_gw']=np.maximum(5-f.supply_buffer_gw,0)
    return f


def run():
    from .price_models import predict_bundle
    OUT.mkdir(parents=True,exist_ok=True)
    source_paths=[SOURCE/'model_inputs.parquet',SOURCE/'predictions.parquet',DATA/'processed/ercot_hourly_research.parquet']
    original_hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    f=pd.read_parquet(source_paths[0]);truth=pd.read_parquet(source_paths[2])
    f=f.merge(truth[['delivery_start_utc','actual_load_mw','actual_wind_mw','actual_solar_mw','actual_net_load_mw']],on='delivery_start_utc',how='left',validate='one_to_one')
    from .preserved_history import fuel_workbook_to_hourly,ZONE_COLS
    raw=DATA/'raw/preserved_sources/IntGenbyFuel2026.xlsx'
    fuel=fuel_workbook_to_hourly(raw.read_bytes(),'2026 diagnostic actuals')
    future=f.loc[f.year.eq(2026),['delivery_start_utc','delivery_date','hour_ending','repeat']].merge(
        fuel.rename(columns={'operating_date':'delivery_date','dst':'repeat'}),on=['delivery_date','hour_ending','repeat'],how='left',validate='one_to_one')
    regional=pd.read_parquet(DATA/'preserved/regional_load_and_storage.parquet')
    regional['actual_load_mw']=regional[ZONE_COLS].sum(axis=1,min_count=8)
    future=future.merge(regional[['interval_start_utc','actual_load_mw']],left_on='delivery_start_utc',right_on='interval_start_utc',how='left',validate='one_to_one')
    for actual,source in [('actual_load_mw','actual_load_mw'),('actual_wind_mw','Wind'),('actual_solar_mw','Solar')]:
        lookup=future.set_index('delivery_start_utc')[source]
        f.loc[f.year.eq(2026),actual]=f.loc[f.year.eq(2026),'delivery_start_utc'].map(lookup)
    f['actual_net_load_mw']=f.actual_load_mw-f.actual_wind_mw-f.actual_solar_mw
    coverage=f.groupby('year').agg(hours=('delivery_start_utc','size'),complete_power_actuals=('actual_net_load_mw','count'))
    coverage.to_csv(OUT/'actual_power_coverage.csv')
    f=add_ramps(f);f['hour_start']=f.delivery_start_utc.dt.tz_convert('America/Chicago').dt.hour
    f['month_number']=f.delivery_date.dt.month
    audit=[]
    for year in [2024,2025,2026]:
        gate=thresholds(f.loc[f.year.lt(year)]);ix=f.year.eq(year)
        for name,values in [('high_load',f.forecast_load_mw.ge(gate['high_load_mw'])),
             ('low_buffer',f.supply_buffer_gw.le(gate['low_buffer_gw'])),
             ('fast_ramp',f.net_ramp_3h_gw.ge(gate['fast_net_ramp_gw'])),
             ('fast_solar_drop',f.solar_drop_3h_gw.ge(gate['fast_solar_drop_gw']))]:
            if name not in f:f[name]=False
            f.loc[ix,name]=values.loc[ix]
        audit.append({'year':year,'n_train':int(f.year.lt(year).sum()),**gate})
    pd.DataFrame(audit).to_csv(OUT/'thresholds.csv',index=False)
    p=pd.read_parquet(source_paths[1]);p=p.loc[p.cohort.eq('capacity_overlap')&p.scheme.isin(['global','buffer_global'])].copy()
    extra=['delivery_start_utc','hour_start','month_number','high_load','low_buffer','fast_ramp','fast_solar_drop',
       'forecast_wind_mw','forecast_solar_mw','actual_load_mw','actual_wind_mw','actual_solar_mw','actual_net_load_mw',
       'net_ramp_1h_gw','net_ramp_3h_gw','solar_drop_1h_gw','solar_drop_3h_gw']
    p=p.merge(f[extra],on='delivery_start_utc',validate='many_to_one')
    keys=['target_name','year','scheme','model']
    summarize(p,keys+['hour_start']).to_csv(OUT/'by_hour.csv',index=False)
    summarize(p,keys+['month_number','hour_start']).to_csv(OUT/'by_month_hour.csv',index=False)
    rows=[]
    for label,mask in scenario_masks(p).items():
        z=summarize(p.loc[mask],keys);z['scenario']=label;rows.append(z)
    scenarios=pd.concat(rows,ignore_index=True)
    totals=scenarios.loc[scenarios.scenario.eq('all'),keys+['absolute_error_sum']].rename(columns={'absolute_error_sum':'total_absolute_error'})
    scenarios=scenarios.merge(totals,on=keys,validate='many_to_one')
    scenarios['absolute_error_share']=scenarios.absolute_error_sum/scenarios.total_absolute_error
    scenarios.to_csv(OUT/'scenarios.csv',index=False)
    # Price-conditioned rows below are retrospective diagnostics, never prediction gates.
    power=[];association=[]
    good=p.actual_net_load_mw.notna()
    for key,g in p.loc[good].groupby(keys):
        for label,mask in scenario_masks(g).items():
            z=g.loc[mask]
            if z.empty:continue
            r=dict(zip(keys,key))|{'scenario':label,'n':len(z)}
            for name in ['load','wind','solar','net_load']:
                err=(z['forecast_'+name+'_mw']-z['actual_'+name+'_mw'])/1000
                r[name+'_mae_gw']=float(err.abs().mean());r[name+'_bias_gw']=float(err.mean())
            power.append(r)
        signed=(g.forecast_net_load_mw-g.actual_net_load_mw)/1000
        categories={'netload_under_2gw':signed.lt(-2),'netload_within_1gw':signed.abs().le(1),'netload_over_2gw':signed.gt(2)}
        for category,mask in categories.items():
            for period,pm in [('all',pd.Series(True,index=g.index)),('20:00-21:59',g.hour_start.isin([20,21])),('above_200',g.actual.gt(200))]:
                z=g.loc[mask&pm]
                if len(z):association.append(dict(zip(keys,key))|{'netload_error_group':category,'period':period}|score(z))
    pd.DataFrame(power).to_csv(OUT/'power_errors.csv',index=False)
    pd.DataFrame(association).to_csv(OUT/'netload_error_price_association.csv',index=False)
    # Identify contiguous >$100 episodes using actual prices, independently of model errors.
    events=[];event_scores=[];event_curves=[]
    for (target,year),g in p.loc[p.scheme.eq('global')&p.model.eq('physical_ols_asinh')].groupby(['target_name','year']):
        z=g.sort_values('delivery_start_utc');high=z.actual.gt(100)
        run=((~high)|z.delivery_start_utc.diff().ne(pd.Timedelta(hours=1))).cumsum()
        for number,episode in z.loc[high].groupby(run.loc[high]):
            eid=f'{target}_{year}_{number}';times=episode.delivery_start_utc
            events.append({'event_id':eid,'target_name':target,'year':year,'start_central':str(times.min().tz_convert('America/Chicago')),
              'end_central':str(times.max().tz_convert('America/Chicago')),'hours':len(episode),'peak_price':float(episode.actual.max()),
              'mean_price':float(episode.actual.mean()),'mean_forecast_buffer_gw':float(episode.supply_buffer_gw.mean())})
            selected=p.loc[p.target_name.eq(target)&p.year.eq(year)&p.delivery_start_utc.isin(times)]
            es=summarize(selected,keys);es['event_id']=eid;event_scores.append(es)
        top=z.loc[high].nlargest(1,'actual')
        if len(top):
            date=top.delivery_date.iloc[0];curves=p.loc[p.target_name.eq(target)&p.delivery_date.eq(date)].copy()
            event_curves.append(curves[['target_name','year','delivery_start_utc','hour_start','scheme','model','actual','prediction',
                'forecast_load_mw','forecast_wind_mw','forecast_solar_mw','forecast_net_load_mw','supply_buffer_gw',
                'actual_load_mw','actual_wind_mw','actual_solar_mw','actual_net_load_mw']])
    pd.DataFrame(events).sort_values(['target_name','year','peak_price'],ascending=[True,True,False]).to_csv(OUT/'high_price_events.csv',index=False)
    pd.concat(event_scores).to_csv(OUT/'event_scores.csv',index=False)
    pd.concat(event_curves).to_csv(OUT/'peak_day_curves.csv',index=False)
    # Frozen-weight sensitivity only: actual future MW is deliberately infeasible information.
    substitutions={'original':[], 'actual_load':['load'],'actual_wind':['wind'],
                   'actual_solar':['solar'],'all_actual_power':['load','wind','solar']}
    oracle=[];parity=[]
    for target in ['DA','RT']:
        for year in ([2024,2025,2026] if target=='DA' else [2024,2025]):
            frame=f.loc[f.year.eq(year)&f.actual_net_load_mw.notna()].sort_values('delivery_start_utc').reset_index(drop=True)
            assert frame[['actual_load_mw','actual_wind_mw','actual_solar_mw']].notna().all().all()
            actual=frame.da_actual if target=='DA' else frame.rt_price_usd_mwh
            for scheme in ['global','buffer_global']:
                for model in MODELS:
                    path=SOURCE/'runs'/f'{target}_{year}_capacity_overlap_{scheme}_{model}.joblib'
                    digest=hashlib.sha256(path.read_bytes()).hexdigest();bundle=joblib.load(path)
                    for label,names in substitutions.items():
                        test=actual_power_frame(frame,names);pred=predict_bundle(bundle,test)
                        evaluation=frame.copy();evaluation['actual']=actual.to_numpy();evaluation['prediction']=pred
                        if label=='original':
                            old=p.loc[p.target_name.eq(target)&p.year.eq(year)&p.scheme.eq(scheme)&p.model.eq(model)&p.delivery_start_utc.isin(frame.delivery_start_utc)].sort_values('delivery_start_utc')
                            np.testing.assert_allclose(pred,old.prediction,rtol=2e-5,atol=.003)
                            parity.append({'target':target,'year':year,'scheme':scheme,'model':model,'max_difference':float(abs(pred-old.prediction.to_numpy()).max())})
                        masks=scenario_masks(evaluation)
                        for period in ['all','16:00-22:59','20:00-21:59','price_above_100','price_above_200']:
                            z=evaluation.loc[masks[period]]
                            if len(z):oracle.append({'target_name':target,'year':year,'scheme':scheme,'model':model,
                               'substitution':label,'period':period,**score(z)})
                    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
            print('Frozen-model diagnosis',target,year,'completed',flush=True)
    pd.DataFrame(oracle).to_csv(OUT/'frozen_actual_power_sensitivity.csv',index=False)
    for path,digest in original_hashes.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    status={'models_trained':False,'model_parameters_changed':False,'original_inputs_and_predictions_unchanged':True,
      'scope':'All five existing models, global and buffer_global, DA/RT2024/25 and DA2026 replay. Actual-power diagnostics2024/25 plus240 matched DA hours September21-30,2026; October generation actuals unavailable.2026 actual load is the sum of eight preserved native regional actual loads.',
      'ramps':'Current minus preceding1/3 hours within the same issue curve, only consecutive UTC hours; first hours remain missing.',
      'gates':'Training-only loadQ75, bufferQ25, positive3h ramp/dropQ75; absolute5GW buffer also retained. Relative low buffer is not an operating-reserve declaration.',
      'frozen_sensitivity':'Future actual power substituted into frozen unified models only; recompute net load, gas interactions via design and buffer. No training, not deployable, not causal attribution and not a new forecast score.',
      'quantity':'Own realized-output forecast research; official wind/solar vintage benchmark remains deferred.',
      'price_conditioning':'Actual high price and actual netload error used only for retrospective diagnosis, not forecasting.',
      'baseline_parity':parity}
    (OUT/'audit.json').write_text(json.dumps(status,indent=2))


if __name__=='__main__':run()
