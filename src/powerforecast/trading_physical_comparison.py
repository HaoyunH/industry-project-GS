"""Matched price/physical ablation, frozen 2023 fits and 2024 policy selection.

Identical timestamps, labels, hyperparameters, sizing and costs. Existing
physical forecasts are OUR independent forecasts, never relabeled as ERCOT.
"""
import json,hashlib
from pathlib import Path
import torch
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from .hourly_price_challengers import physical_features
from .trading_model_expansion import fit_neural
from .trading_walkforward import cached_neural,select_margins
from .trading_two_sided import combine_orders
from .next_day_trading import audit_inputs,auction_replay
from .trading_daily_quotes import quote_orders,WIDTHS
from .trading_quote_account import account_replay
from .trading_performance import daily_sharpe
from .trading_sizing import metrics
from .trading_jump_sizing import hit_statistics
B=Path(__file__).resolve().parents[2];OUT=B/'output/trading_physical_comparison'
GROUPS=['prices_calendar','plus_physical','plus_supply_buffer']
MODELS=['ols','ridge','elastic_net','random_forest','lightgbm','xgboost','ann','rnn','lstm']

def admissible_days(f):
    good=np.ones(len(f),bool)
    for c in ['component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc','capacity_available_at_utc']:
        good &=pd.to_datetime(f[c],utc=True).le(f.issue_at_utc).to_numpy()
    f=f.loc[good].copy();keep=[]
    for day,g in f.groupby('delivery_date'):
        grid=pd.date_range(day.tz_localize('America/Chicago'),(day+pd.Timedelta(days=1)).tz_localize('America/Chicago'),freq='h',inclusive='left').tz_convert('UTC')
        if pd.DatetimeIndex(g.delivery_start_utc).equals(grid):keep.append(day)
    return f.loc[f.delivery_date.isin(keep)].reset_index(drop=True)

def panel():
    old=pd.read_parquet(B/'code/reports/market_regimes_extended/model_inputs.parquet')
    new=pd.read_parquet(B/'output/trading_physical_2026/physical_inputs_2026.parquet')
    f=admissible_days(pd.concat([old.loc[old.delivery_date.dt.year.lt(2026)],new],ignore_index=True).sort_values('delivery_start_utc').reset_index(drop=True))
    p=pd.read_parquet(B/'output/trading_walkforward/price_panel.parquet');m=pd.read_parquet(B/'output/trading_walkforward/features.parquet')
    market=m.filter(like='market_').set_axis(p.delivery_start_utc)
    p=p.set_index('delivery_start_utc');f['rt_price_usd_mwh']=p.rt_price_usd_mwh.reindex(f.delivery_start_utc).to_numpy();f['da_actual']=p.da_actual.reindex(f.delivery_start_utc).to_numpy()
    assert f[['rt_price_usd_mwh','da_actual']].notna().all().all()
    audit_inputs(f)
    phys=physical_features(f,'RT');cal=phys.filter(like='calendar_')
    price=pd.concat([cal,market.reindex(f.delivery_start_utc).reset_index(drop=True)],axis=1)
    full=pd.concat([price,phys.drop(columns=list(cal))],axis=1)
    supply=full.copy()
    for c in ['supply_buffer_gw','supply_buffer_fraction','buffer_below_5_gw']:supply['planning_'+c]=f[c].to_numpy()
    xs=dict(zip(GROUPS,[price,full,supply]))
    cutoffval=f.loc[f.delivery_date.dt.year.eq(2024),'issue_at_utc'].min();cutofftest=f.loc[f.delivery_date.dt.year.eq(2025),'issue_at_utc'].min()
    ready=pd.DatetimeIndex(f.delivery_date+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    train=f.delivery_date.dt.year.eq(2023)&(ready<=cutoffval);val=f.delivery_date.dt.year.eq(2024)&(ready<=cutofftest);test=f.delivery_date.dt.year.ge(2025)
    f['split']=np.select([train,val,test],['train','validation','test'],default='purged');f['label_ready_utc']=ready
    f.to_parquet(OUT/'panel.parquet',index=False)
    audit=dict(groups={g:list(x) for g,x in xs.items()},models=MODELS,provider='Own cross-fitted physical forecasts, NOT ERCOT published forecasts',
      splits={s:dict(start=str(z.delivery_date.min().date()),end=str(z.delivery_date.max().date()),days=z.delivery_date.nunique()) for s,z in f.groupby('split')},
      label_purge='Training labels ready no later than first validation issue. Validation labels ready no later than first 2025 test issue.',
      limits='Already explored historical years, final/revised archives, declared publication timing. No newly untouched test. No gas, live battery dispatch, news or outage features.',
      controls='Identical rows, price features, estimator hyperparameters, initial capital10m,1MW requested,integer MW,9000positive stress,2%daily/10%pending,7daycashdelay,10%drawdownstop. Buffers selected2024 and frozen for2025/26.')
    (OUT/'design.json').write_text(json.dumps(audit,indent=2,default=str)+'\n')
    for g,x in xs.items():x.to_parquet(OUT/f'{g}_features.parquet',index=False)
    return f,xs,train,val,test

def estimator(name):
    return {'ols':lambda:LinearRegression(),'ridge':lambda:Ridge(alpha=100.),'elastic_net':lambda:ElasticNet(alpha=.25,l1_ratio=.5,max_iter=20000),
      'random_forest':lambda:RandomForestRegressor(n_estimators=150,min_samples_leaf=40,max_features=.8,n_jobs=1,random_state=17),
      'lightgbm':lambda:LGBMRegressor(n_estimators=200,num_leaves=11,min_child_samples=100,learning_rate=.035,reg_lambda=20,n_jobs=1,verbosity=-1,random_state=17),
      'xgboost':lambda:XGBRegressor(n_estimators=200,max_depth=3,min_child_weight=50,learning_rate=.035,reg_lambda=20,n_jobs=1,random_state=17)}[name]()

def score(g):
    e=g.predicted_rt-g.rt_price_usd_mwh;sp=g.predicted_spread-(g.rt_price_usd_mwh-g.da_actual);stress=g.rt_price_usd_mwh.ge(200);alarm=g.predicted_rt.ge(200)
    evening=g.hour_ending.between(20,23)
    return dict(hours=len(g),rt_mae=float(e.abs().mean()),rt_rmse=float(np.sqrt((e**2).mean())),rt_bias=float(e.mean()),spread_mae=float(sp.abs().mean()),evening_mae=float(e[evening].abs().mean()),spike_hours=int(stress.sum()),spike_mae=float(e[stress].abs().mean()) if stress.any() else None,spike_recall=float(alarm[stress].mean()) if stress.any() else None,false_alarm_hours=int((alarm&~stress).sum()))

def run():
    OUT.mkdir(parents=True,exist_ok=True);f,xs,tr,va,te=panel();rows=[];acc=[];rules=[]
    for group,x in xs.items():
      for model in MODELS:
        name=group+'__'+model;folder=OUT/'models'/name;folder.mkdir(parents=True,exist_ok=True);pred={}
        for target,y in [('rt',f.rt_price_usd_mwh),('spread',f.rt_price_usd_mwh-f.da_actual)]:
          path=folder/f'{target}.joblib'
          if model in ['ann','rnn','lstm']:
            pred[target]=cached_neural(x,f.delivery_date,tr,y,model,folder/f'{target}.npz')
          else:
            if path.exists():bundle=joblib.load(path);fit=bundle['model']
            else:
              fit=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),estimator(model));fit.fit(x.loc[tr],y.loc[tr]);joblib.dump(dict(model=fit,features=list(x),train_dates=[str(f.loc[tr].delivery_date.min()),str(f.loc[tr].delivery_date.max())]),path)
            pred[target]=fit.predict(x)
        z=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual','split']].copy();z['predicted_rt']=pred['rt'];z['predicted_spread']=pred['spread'];z.to_parquet(folder/'predictions.parquet',index=False)
        if not np.isfinite(z[['predicted_rt','predicted_spread']]).all().all():raise ValueError('Nonfinite forecast '+name)
        for year,g in z.loc[te&f.hour_ending.between(7,22)].groupby(z.delivery_date.dt.year):acc.append(dict(group=group,model=model,year=int(year),**score(g)))
        policies=[('hourly',False),('daily_average',True)]
        for style,symmetric in policies:
          valid=z.loc[va&f.hour_ending.between(7,22)].copy();testing=z.loc[te&f.hour_ending.between(7,22)].copy()
          if not symmetric:
            chosen,_=select_margins(valid);sides={}
            for side in ['buy','sell']:
              o,_=auction_replay(testing,chosen[side]['threshold'],side=side,manage_account=False)
              if not chosen[side]['enabled']:o[['order_mw','filled_mw']]=0.
              sides[side]=o
            orders=combine_orders(sides['buy'],sides['sell'])
          else:
            def daily(v):return v.groupby('delivery_date').agg(issue_at_utc=('issue_at_utc','first'),predicted_peak=('predicted_rt','mean')).reset_index()
            raw=z[['delivery_date','delivery_start_utc','hour_ending','rt_price_usd_mwh','da_actual']];raw=raw.loc[raw.hour_ending.between(7,22)]
            opts=[]
            for width in WIDTHS:
              _,d=account_replay(quote_orders(daily(valid),raw,width),symmetric=True,cost=1.);opts.append((float(d.net_pnl.sum()),width))
            best,width=max(opts,key=lambda r:(r[0],r[1]));chosen=dict(width=width,enabled=best>0,validation_pnl=best);orders=quote_orders(daily(testing),raw,width,best>0)
          o,d=account_replay(orders,symmetric=symmetric,cost=1.);o.to_parquet(folder/f'{style}_orders.parquet',index=False);d.to_csv(folder/f'{style}_daily.csv',index=False);rules.append(dict(group=group,model=model,style=style,rule=chosen))
          for cost in [0.,1.]:
            dc=d.copy();dc.net_pnl=dc.gross_pnl-cost*dc.filled_mwh
            oc=o.copy();oc.sized_net_pnl=oc.sized_filled_mw*(oc.rt_price_usd_mwh-oc.da_actual)-cost*oc.sized_filled_mw.abs()
            for year,dy in [(0,dc),*list(dc.groupby(dc.delivery_date.dt.year))]:
              oy=oc if year==0 else oc.loc[oc.delivery_date.dt.year.eq(year)]
              rows.append(dict(group=group,model=model,style=style,cost=cost,year=int(year),**metrics(dy),**{k:v for k,v in hit_statistics(dy,oy).items() if k!='net_pnl'},**daily_sharpe(dy,capital=10000000.)))
        pd.DataFrame(rows).to_csv(OUT/'strategy_metrics.csv',index=False);pd.DataFrame(acc).to_csv(OUT/'forecast_metrics.csv',index=False);(OUT/'selected_rules.json').write_text(json.dumps(rules,indent=2)+'\n');print('Completed',name,flush=True)
    # Matched recent-hour median control uses same rows, selection and account.
    print('Done all matched fitted models',flush=True)

def controls():
    f=pd.read_parquet(OUT/'panel.parquet');x=pd.read_parquet(OUT/'prices_calendar_features.parquet');z=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual','split']].copy()
    z['predicted_rt']=x.market_rt_hour_27d_median;z['predicted_spread']=x.market_rt_hour_27d_median-x.market_da_hour_27d_median
    valid=z.loc[z.split.eq('validation')&z.hour_ending.between(7,22)];testing=z.loc[z.split.eq('test')&z.hour_ending.between(7,22)];rows=[]
    for style,symmetric in [('hourly',False),('daily_average',True)]:
      if not symmetric:
        chosen,_=select_margins(valid);sides={}
        for side in ['buy','sell']:
          o,_=auction_replay(testing,chosen[side]['threshold'],side=side,manage_account=False)
          if not chosen[side]['enabled']:o[['order_mw','filled_mw']]=0.
          sides[side]=o
        orders=combine_orders(sides['buy'],sides['sell'])
      else:
        def daily(v):return v.groupby('delivery_date').agg(issue_at_utc=('issue_at_utc','first'),predicted_peak=('predicted_rt','mean')).reset_index()
        raw=z.loc[z.hour_ending.between(7,22),['delivery_date','delivery_start_utc','hour_ending','rt_price_usd_mwh','da_actual']];opts=[]
        for width in WIDTHS:
          _,d=account_replay(quote_orders(daily(valid),raw,width),symmetric=True,cost=1.);opts.append((float(d.net_pnl.sum()),width))
        best,width=max(opts,key=lambda r:(r[0],r[1]));orders=quote_orders(daily(testing),raw,width,best>0)
      o,d=account_replay(orders,symmetric=symmetric,cost=1.);folder=OUT/'models/median_control';folder.mkdir(exist_ok=True);o.to_parquet(folder/f'{style}_orders.parquet',index=False);d.to_csv(folder/f'{style}_daily.csv',index=False)
      for cost in [0.,1.]:
        dc=d.copy();dc.net_pnl=dc.gross_pnl-cost*dc.filled_mwh;oc=o.copy();oc.sized_net_pnl=oc.sized_filled_mw*(oc.rt_price_usd_mwh-oc.da_actual)-cost*oc.sized_filled_mw.abs()
        for year,dy in [(0,dc),*list(dc.groupby(dc.delivery_date.dt.year))]:
          oy=oc if year==0 else oc.loc[oc.delivery_date.dt.year.eq(year)]
          rows.append(dict(group='median_control',model='median',style=style,cost=cost,year=int(year),**metrics(dy),**{k:v for k,v in hit_statistics(dy,oy).items() if k!='net_pnl'},**daily_sharpe(dy,capital=10000000.)))
    pd.DataFrame(rows).to_csv(OUT/'median_strategy_metrics.csv',index=False)

if __name__=='__main__':
    import sys
    if '--controls-only' not in sys.argv:run()
    controls()
