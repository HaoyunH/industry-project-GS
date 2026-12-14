"""Recover point-in-time 2026 physical forecasts for frozen trading models.

Archived forecast weather, saved upstream model versions and published planning
capacity only. No realized delivery-day power or weather is used as a predictor.
"""
import argparse
import hashlib
import json
import shutil
import os
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path

import torch
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from . import hrrr,renewable_weather
from .config import DATA
from .hrrr import decision_time
from .regional_history import attach_regions,ZONES
from .physical_price import component_x,daylight
from .capacity_buffer import attach_capacity,parse_workbook
from .hourly_price_challengers import physical_features,market_features,recent_shape
from .next_day_trading import auction_replay,audit_inputs
from .trading_sizing import size_replay,metrics,prior_risk,POLICIES
from .trading_performance import daily_sharpe,capital_statistics
from .trading_jump_sizing import hit_statistics
from .trading_latest import history_from_prices,complete_hourly

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_physical_2026'
ORIGINAL_WEATHER=(Path(os.environ['POWERFORECAST_WEATHER_REUSE_ROOT'])
                  if os.environ.get('POWERFORECAST_WEATHER_REUSE_ROOT') else None)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def validate_weather(frame,issue):
    if frame.empty or not np.isfinite(frame.value).all():raise ValueError('Missing forecast weather')
    for col in ['available_at_utc','published_at_utc','model_init_utc']:
        if not (pd.to_datetime(frame[col],utc=True)<=issue).all():raise ValueError('Post-cutoff weather '+col)
    if not pd.to_datetime(frame.issue_at_utc,utc=True).eq(issue).all():raise ValueError('Weather issue mismatch')


def collect_weather(workers=8):
    OUT.mkdir(parents=True,exist_ok=True);weather=OUT/'weather'
    # Keep downloads separate from shipped source files and prior experiments.
    hrrr.DATA=weather;renewable_weather.DATA=weather
    tg=DATA/'raw/hrrr/grid_2026_extension.json';wg=DATA/'raw/renewable_weather/grid_2026_extension.json'
    tempgrid=json.loads(tg.read_text()) if tg.exists() else hrrr.grid_for('2026-01-01')
    windgrid=json.loads(wg.read_text()) if wg.exists() else renewable_weather.make_grid()
    def one(day):
        name=str(day.date());issue=decision_time(day);result={}
        for kind,processed,manifest_folder in [('temperature','processed/hrrr_daily','raw/hrrr/days'),
                                                ('wind_cloud','processed/renewable_weather_daily','raw/renewable_weather/days')]:
            target=weather/processed/(name+'.parquet');manifest=weather/manifest_folder/(name+'.json')
            if not (target.exists() and manifest.exists()):
                for original in [DATA]+([ORIGINAL_WEATHER] if ORIGINAL_WEATHER else []):
                    source=original/processed/(name+'.parquet');meta=original/manifest_folder/(name+'.json')
                    if source.exists() and meta.exists():
                        target.parent.mkdir(parents=True,exist_ok=True);manifest.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copyfile(source,target);shutil.copyfile(meta,manifest);break
            if not (target.exists() and manifest.exists()):
                try:
                    if kind=='temperature':hrrr.collect_day(day,tempgrid)
                    else:renewable_weather.collect_day(day,windgrid)
                except Exception:
                    # Alternative extended forecast still has to pass the same
                    # original-version and cycle-latency cutoff; never relax it.
                    if kind=='temperature':hrrr.collect_day(day,tempgrid,cycle_hour=12)
                    else:renewable_weather.collect_day(day,windgrid,cycle_hour=12)
            f=pd.read_parquet(target);validate_weather(f,issue)
            meta=json.loads(manifest.read_text());objects=meta['objects']
            if max(pd.Timestamp(r['last_modified_utc']) for r in objects)>issue:raise ValueError('Archived version too late')
            result[kind]=dict(rows=len(f),panel_sha256=sha(target),manifest_sha256=sha(manifest),
                object_bytes=sum(r['bytes'] for r in objects),available_at_utc=str(pd.to_datetime(f.available_at_utc,utc=True).max()))
        return dict(delivery_date=name,status='admitted',issue_at_utc=str(issue),**result)
    rows=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        tasks={pool.submit(one,d):d for d in pd.date_range('2026-01-01','2026-12-03')}
        for i,future in enumerate(as_completed(tasks),1):
            day=tasks[future]
            try:rows.append(future.result())
            except Exception as e:rows.append(dict(delivery_date=str(day.date()),status='rejected',error=str(e)))
            if i%20==0 or i==len(tasks):
                (OUT/'weather_collection.json').write_text(json.dumps(sorted(rows,key=lambda r:r['delivery_date']),indent=2))
                print('Weather checked',i,'/',len(tasks),'admitted',sum(r['status']=='admitted' for r in rows),flush=True)
    return rows


def model_eligibility(issue,versions):
    eligible=[(year,pd.Timestamp(stamp)) for year,stamp in versions.items() if pd.Timestamp(stamp)<=issue]
    if not eligible:raise ValueError('No upstream training labels available at issue')
    return max(eligible)[0]


def physical_panel():
    packaged=BASE/'code/reports/final_project/physical_extension'
    if not (OUT/'models').exists() and (packaged/'upstream_models').exists():
        OUT.mkdir(parents=True,exist_ok=True);shutil.copytree(packaged/'upstream_models',OUT/'models')
    if not (OUT/'december_capacity.parquet').exists() and (packaged/'december_capacity.parquet').exists():
        shutil.copyfile(packaged/'december_capacity.parquet',OUT/'december_capacity.parquet')
    records=json.loads((OUT/'weather_collection.json').read_text());parts=[]
    profiles=pd.read_parquet(DATA/'feature_store/regional_load_profiles.parquet')
    publications={int(r['year']):pd.Timestamp(r['available_at_utc']) for r in json.loads((DATA/'raw/load_archive/publication_manifest.json').read_text())}
    renewable_meta={};renewable_models={};regional_models={}
    native=json.loads((BASE/'code/reports/battery_outage/renewable_models/manifest.json').read_text())
    for year in [2025,2026]:
        for target in ['wind','solar']:
            p=OUT/f'models/{year}_{target}.json';meta=json.loads(p.read_text())
            if year==2026:meta['label_publication_max']=native[f'{year}_{target}']['labels_available_at_utc']
            renewable_meta[year,target]=meta;renewable_models[year,target]=lgb.Booster(model_file=str(OUT/f'models/{year}_{target}.txt'))
        regional_models[year]={z:dict(json.loads((OUT/f'models/{year}_load_{z}.json').read_text()),
            model=lgb.Booster(model_file=str(OUT/f'models/{year}_load_{z}.txt'))) for z in ZONES}
    ledger=pd.read_parquet(DATA/'feature_store/planning_capacity_vintages.parquet')
    if (OUT/'december_capacity.parquet').exists():ledger=pd.concat([ledger,pd.read_parquet(OUT/'december_capacity.parquet')],ignore_index=True)
    for record in records:
        if record['status']!='admitted':continue
        day=pd.Timestamp(record['delivery_date']);issue=decision_time(day)
        temp=pd.read_parquet(OUT/'weather/processed/hrrr_daily'/f'{day.date()}.parquet')
        wind=pd.read_parquet(OUT/'weather/processed/renewable_weather_daily'/f'{day.date()}.parquet')
        validate_weather(temp,issue);validate_weather(wind,issue)
        start=day.tz_localize('America/Chicago');end=(day+pd.Timedelta(days=1)).tz_localize('America/Chicago')
        keys=pd.date_range(start,end,freq='h',inclusive='left').tz_convert('UTC')
        f=pd.DataFrame(dict(delivery_start_utc=keys,delivery_date=day,issue_at_utc=issue,hour_ending=keys.tz_convert('America/Chicago').hour+1))
        for name,g in temp.groupby('location'):
            f['temperature_'+name]=g.set_index('delivery_start_utc').value.reindex(keys).to_numpy()
        wind['column']=wind.feature+'_'+wind.location
        for name,g in wind.groupby('column'):
            f[name]=g.set_index('delivery_start_utc').value.reindex(keys).to_numpy()
        for name,(lat,lon) in renewable_weather.SITES.items():
            f['daylight_'+name]=daylight(f.delivery_start_utc,lat,lon)
            f['cloud_daylight_'+name]=f['daylight_'+name]*(1-f['total_cloud_cover_forecast_pct_'+name]/100)
        f=attach_regions(f,profiles=profiles);x=component_x(f)
        ryear=model_eligibility(issue,{y:publications[y-1] for y in [2025,2026]})
        load=np.zeros(len(f))
        for zone,bundle in regional_models[ryear].items():
            if pd.Timestamp(bundle['train_end']).tz_localize('America/Chicago').tz_convert('UTC')>=issue:raise ValueError('Regional target leakage')
            f['forecast_'+zone+'_mw']=np.maximum(0,bundle['model'].predict(x[bundle['features']],num_threads=1)*bundle['level_mw'])
            load+=f['forecast_'+zone+'_mw'].to_numpy()
        f['forecast_load_mw']=load
        f['load_labels_available_at_utc']=publications[ryear-1];f['load_model_version']=ryear
        for target in ['wind','solar']:
            year=model_eligibility(issue,{y:renewable_meta[y,target]['label_publication_max'] for y in [2025,2026]})
            meta=renewable_meta[year,target]
            f['forecast_'+target+'_mw']=np.maximum(0,renewable_models[year,target].predict(x[meta['features']],num_threads=1)*meta['annual_mean_projection_mw'])
            f[target+'_model_version']=year
        f['component_labels_available_at_utc']=max(pd.Timestamp(renewable_meta[int(f[t+'_model_version'].iloc[0]),t]['label_publication_max']) for t in ['wind','solar'])
        f['weather_available_at_utc']=max(pd.to_datetime(temp.available_at_utc,utc=True).max(),pd.to_datetime(wind.available_at_utc,utc=True).max())
        f['forecast_net_load_mw']=f.forecast_load_mw-f.forecast_wind_mw-f.forecast_solar_mw
        f=attach_capacity(f,ledger)
        for clock in ['load_labels_available_at_utc','component_labels_available_at_utc','weather_available_at_utc','region_available_at_utc']:
            if not pd.to_datetime(f[clock],utc=True).le(f.issue_at_utc).all():raise ValueError('Physical source unavailable: '+clock)
        parts.append(f)
    result=pd.concat(parts,ignore_index=True).sort_values('delivery_start_utc').reset_index(drop=True)
    result.to_parquet(OUT/'physical_inputs_2026.parquet',index=False)
    print('Recovered physical inputs',len(result),'hours',result.delivery_date.nunique(),'days',flush=True)
    return result


def neural_predict(x,dates,kind,target):
    from .trading_model_expansion import SequenceModel
    from .price_models import panel
    path=BASE/f'output/trading_model_expansion/{kind}_{target}'
    meta=joblib.load(path.with_suffix('.joblib'))
    z=meta['imputer'].transform(x[meta['features']]);z=meta['scaler'].transform(z).clip(-10,10)
    values,valid=panel(z,dates)
    model=SequenceModel(z.shape[1],kind)
    with np.load(path.with_suffix('.npz')) as weights:
        model.load_state_dict({k:torch.tensor(weights[k]) for k in weights.files})
    model.eval();torch.set_num_threads(1)
    with torch.no_grad():prediction=model(torch.tensor(values))[torch.tensor(valid)].numpy()
    return prediction*meta['target_scale']+meta['target_mean']


def frozen_ar(history,frame,name,target):
    from statsmodels.tsa.arima.model import ARIMA
    order=(1,0,0) if name=='ar1' else (1,0,1)
    saved=joblib.load(BASE/f'output/trading_model_expansion/arma{order[0]}{order[2]}_{target}.joblib')
    source=history.set_index('delivery_date').sort_index()
    source['value']=source.rt_total/16 if target=='rt' else source.rt_minus_da_block/16
    result=np.empty(len(frame))
    for day,g in frame.groupby('delivery_date',sort=True):
        issue=g.issue_at_utc.iloc[0];known=source.loc[source.available_at_utc.le(issue)&(source.index>=pd.Timestamp('2023-01-01')),'value']
        grid=pd.date_range(known.index.min(),known.index.max(),freq='D')
        steps=(pd.Timestamp(day)-grid[-1]).days
        if steps<1:raise ValueError('Future AR label')
        model=ARIMA(known.reindex(grid).to_numpy(),order=order,trend='c').filter(saved['params'])
        result[g.index]=model.forecast(steps)[-1]
    return result


def predict_all():
    new=pd.read_parquet(OUT/'physical_inputs_2026.parquet')
    old=pd.read_parquet(BASE/'code/reports/market_regimes_extended/model_inputs.parquet')
    old=old.loc[old.delivery_date.dt.year.eq(2025)].copy()
    f=pd.concat([old,new],ignore_index=True).sort_values('delivery_start_utc').reset_index(drop=True)
    known_capacity=f.capacity_available_at_utc.notna()&f.dispatchable_capacity_mw.notna()
    (f.loc[~known_capacity,['delivery_date','delivery_start_utc','issue_at_utc']]).to_csv(OUT/'missing_capacity_rows.csv',index=False)
    # Evaluate a common complete-day cohort for all physical and price controls.
    rejected=set(f.loc[~known_capacity,'delivery_date'])
    f=f.loc[~f.delivery_date.isin(rejected)].reset_index(drop=True)
    audit_inputs(f)
    latest=BASE/'output/trading_latest'
    new_rt=complete_hourly(pd.read_parquet(latest/'rt_source_prices.parquet').set_index('delivery_start_utc').price)
    new_da=pd.read_parquet(latest/'da_source_prices.parquet').set_index('delivery_start_utc').price
    from .hourly_price_challengers import archive_series
    rt,da=archive_series(BASE/'output/rt15')
    rt=pd.concat([rt.loc[rt.index.tz_convert('America/Chicago').year<2026],new_rt]).sort_index()
    da=pd.concat([da.loc[da.index.tz_convert('America/Chicago').year<2026],new_da]).sort_index()
    x=pd.concat([physical_features(f,'RT'),market_features(f,rt,da),recent_shape(f,rt,da)],axis=1)
    enhanced=x.copy()
    for c in ['supply_buffer_gw','supply_buffer_fraction','buffer_below_5_gw']:enhanced['planning_'+c]=f[c]
    enhanced.assign(delivery_start_utc=f.delivery_start_utc,issue_at_utc=f.issue_at_utc).to_parquet(OUT/'model_features.parquet',index=False)
    f['rt_price_usd_mwh']=rt.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    f['da_actual']=da.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    if f[['rt_price_usd_mwh','da_actual']].isna().any().any():raise ValueError('Missing price target')
    pairs={};models=[]
    for name in ['ols_seasonal','ols_dynamic','elastic_net','random_forest','lightgbm_calendar_price','lightgbm_planning','xgboost']:
        pair={}
        for target in ['rt','spread']:
            path=BASE/f'output/trading_model_expansion/{name}_{target}.joblib';bundle=joblib.load(path)
            pair[target]=bundle['model'].predict(enhanced[bundle['features']])
            models.append(dict(model=name,target=target,sha256=sha(path),features=bundle['features']))
        pairs[name]=pair;print('Predicted frozen',name,flush=True)
    for name in ['ann','rnn','lstm']:
        pairs[name]={target:neural_predict(enhanced,f.delivery_date,name,target) for target in ['rt','spread']}
        print('Predicted frozen',name,flush=True)
    history=history_from_prices(rt,da);history.to_csv(OUT/'market_risk_history.csv',index=False)
    for name in ['ar1','arma11']:
        pairs[name]={target:frozen_ar(history,f,name,target) for target in ['rt','spread']}
        print('Filtered frozen',name,flush=True)
    for name in ['ridge','lightgbm']:
        pairs[name]={}
        for target in ['rt','spread']:
            path=BASE/f'output/next_day_trading/{name}_{target}_trained_2023.joblib';model=joblib.load(path)
            pairs[name][target]=model.predict(x[list(model.feature_names_in_)])
            models.append(dict(model=name,target=target,sha256=sha(path),features=list(model.feature_names_in_)))
    dam=joblib.load(BASE/'output/next_day_trading/lightgbm_da_trained_2023.joblib')
    pairs['separate_rt_da']=dict(rt=pairs['lightgbm']['rt'],spread=pairs['lightgbm']['rt']-dam.predict(x[list(dam.feature_names_in_)]))
    pairs['recent']=dict(rt=x.market_rt_hour_27d_median.to_numpy(),spread=(x.market_rt_hour_27d_median-x.market_da_hour_27d_median).to_numpy())
    pairs['no_trade']=dict(rt=pairs['recent']['rt'],spread=np.full(len(f),-1e9))
    pairs['always_buy']=dict(rt=pairs['recent']['rt'],spread=np.full(len(f),1e9))
    ids=['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']
    prediction=f[ids].copy()
    for name,pair in pairs.items():
        for target,values in pair.items():prediction[name+'_'+target]=values
    prediction.to_parquet(OUT/'all_model_predictions.parquet',index=False)
    (OUT/'forecast_contract.json').write_text(json.dumps(dict(price_model_training='2023, no refit',threshold_selection='2024, unchanged',
        new_input_semantics='Recovered archived weather; latest publication-eligible saved annual component model. Older 2025 fit used until 2025 labels became available in February 2026.',
        physical_2026_days=int(new.delivery_date.nunique()),common_2026_days=int(f.loc[f.delivery_date.dt.year.eq(2026),'delivery_date'].nunique()),
        excluded_capacity_days=list(map(str,sorted(rejected))),models=models),indent=2))
    return prediction


def replay():
    f=pd.read_parquet(OUT/'all_model_predictions.parquet')
    f=f.loc[f.hour_ending.between(7,22)].reset_index(drop=True)
    history=pd.read_csv(OUT/'market_risk_history.csv',parse_dates=['delivery_date','available_at_utc'])
    thresholds={r['model']:r['threshold'] for folder in ['next_day_trading','trading_model_expansion']
                for r in json.loads((BASE/f'output/{folder}/run.json').read_text())['thresholds']}
    ref=json.loads((BASE/'output/trading_position_sizing/sizing_rules.json').read_text())['reference_vol_2024_median']
    cache={}
    for issue in f.issue_at_utc.unique():
        for side in ['buy','sell']:cache[(pd.Timestamp(issue),side)]=prior_risk(history,pd.Timestamp(issue),side)
    names=[n for n in thresholds if '_matched' not in n]
    rows=[];capital_rows=[];parity=[]
    for label in names:
        side='sell' if label.startswith('sell_') else 'buy'
        source=label.removeprefix('sell_')
        if source=='recent_spread':source='recent'
        column=source+'_rt'
        if column not in f:raise ValueError('Missing frozen forecast '+label)
        target=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
        target['predicted_rt']=f[column];target['predicted_spread']=f[source+'_spread']
        orders,_=auction_replay(target,thresholds[label],side=side)
        for policy in POLICIES:
            costs=[1.,5.] if policy=='constant_1mw' else [1.]
            for cost in costs:
                ledger,daily=size_replay(orders,history,policy,side,thresholds[label],ref,cost=cost,risk_cache=cache)
                if cost==1.:
                    # Compact ledgers avoid duplicating wide model inputs.
                    ledger.to_parquet(OUT/f'{label}_{policy}_orders.parquet',index=False)
                    daily.to_csv(OUT/f'{label}_{policy}_daily.csv',index=False)
                for year,g in daily.groupby(daily.delivery_date.dt.year):
                    o=ledger.loc[pd.to_datetime(ledger.delivery_date).dt.year.eq(year)]
                    rows.append(dict(model=label,policy=policy,cost=cost,year=int(year),threshold=thresholds[label],
                        **metrics(g),**{k:v for k,v in hit_statistics(g,o).items() if k!='net_pnl'},**daily_sharpe(g)))
                    if cost==1.:capital_rows.append(dict(model=label,policy=policy,year=int(year),**capital_statistics(o,g)))
        pd.DataFrame(rows).to_csv(OUT/'physical_strategy_metrics.csv',index=False)
        pd.DataFrame(capital_rows).to_csv(OUT/'capital_metrics.csv',index=False)
        print('Replayed all sizing policies',label,flush=True)
    (OUT/'replay_contract.json').write_text(json.dumps(dict(years=[2025,2026],models=names,policies=list(POLICIES),
        account_capital=5000000,continuous_account=True,annualization=365,
        sharpe='Active PnL / fixed initial capital; eligible no-trade dates retained; missing-input days excluded, not zero-filled; cash benchmark zero; no funding costs.',
        limits=['Original historical price versions not fully certified; January 2026 resettlement is explicitly audited.',
                '2026 physical upstream fallback is declared; no price-model refits or buffer reselection.',
                'All results are historical auction simulations, not actual broker margin/execution.']),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--collect',action='store_true');p.add_argument('--panel',action='store_true');p.add_argument('--predict',action='store_true');p.add_argument('--replay',action='store_true');p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.collect:collect_weather(a.workers)
    if a.panel:physical_panel()
    if a.predict:predict_all()
    if a.replay:replay()
