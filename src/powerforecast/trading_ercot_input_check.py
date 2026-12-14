"""Short-cohort ERCOT input substitution diagnostic, NOT ERCOT-trained models.

Frozen models trained on own forecast inputs receive native published forecasts.
The input-distribution change means results are exploratory, not an isolated
estimate of gains from training with ERCOT forecast history.
"""
from pathlib import Path
import json
import torch,joblib
import numpy as np,pandas as pd
from .trading_physical_comparison import OUT,MODELS,score
from .hourly_price_challengers import physical_features
from .trading_walkforward import cached_neural
from .next_day_trading import auction_replay
from .trading_two_sided import combine_orders
from .trading_quote_account import account_replay
from .trading_sizing import metrics
from .trading_performance import daily_sharpe
ROOT=OUT/'ercot_vintages'

def align_forecasts(frame,records):
    left=frame[['delivery_start_utc','issue_at_utc']].copy();left['order']=np.arange(len(left))
    right=records.rename(columns={'delivery_hour':'delivery_start_utc'}).copy()
    for c in ['delivery_start_utc','available_at_utc']:right[c]=pd.to_datetime(right[c],utc=True).astype('datetime64[ns, UTC]')
    left.delivery_start_utc=pd.to_datetime(left.delivery_start_utc,utc=True).astype('datetime64[ns, UTC]');left.issue_at_utc=pd.to_datetime(left.issue_at_utc,utc=True).astype('datetime64[ns, UTC]')
    x=pd.merge_asof(left.sort_values('issue_at_utc'),right.sort_values('available_at_utc'),left_on='issue_at_utc',right_on='available_at_utc',by='delivery_start_utc',direction='backward',tolerance=pd.Timedelta(hours=3)).sort_values('order')
    valid=x.available_at_utc.notna()
    assert (x.loc[valid,'available_at_utc']<=x.loc[valid,'issue_at_utc']).all()
    return x.reset_index(drop=True)

def replace_inputs(f,official,mode):
    g=f.copy()
    for variable in (['load'] if mode=='ercot_load' else ['load','wind','solar']):g['forecast_'+variable+'_mw']=official['ercot_'+variable+'_mw'].to_numpy()
    g['forecast_net_load_mw']=g.forecast_load_mw-g.forecast_wind_mw-g.forecast_solar_mw
    g['supply_buffer_gw']=g.dispatchable_capacity_gw-g.forecast_net_load_mw/1000.
    g['supply_buffer_fraction']=(g.dispatchable_capacity_mw-g.forecast_load_mw)/g.dispatchable_capacity_mw
    g['buffer_below_5_gw']=np.maximum(5-g.supply_buffer_gw,0.)
    return g

def run():
    f=pd.read_parquet(OUT/'panel.parquet');test=f.split.eq('test')&f.delivery_date.dt.year.eq(2026);f=f.loc[test].reset_index(drop=True)
    official=f[['delivery_start_utc','delivery_date','issue_at_utc']].copy()
    coverage=[]
    for variable in ['load','wind','solar']:
      r=pd.read_parquet(ROOT/f'{variable}_vintages.parquet');x=align_forecasts(f,r)
      official['ercot_'+variable+'_mw']=x.value;official[variable+'_published_at']=x.posted;official[variable+'_available_at']=x.available_at_utc;official[variable+'_doc_id']=x.doc_id
      coverage.append(dict(variable=variable,rows=r.shape[0],publication_start=str(r.posted.min()),publication_end=str(r.posted.max()),admitted_hours=int(x.value.notna().sum()),earliest_delivery=str(f.loc[x.value.notna(),'delivery_date'].min()),latest_delivery=str(f.loc[x.value.notna(),'delivery_date'].max())))
    present=official[['ercot_'+v+'_mw' for v in ['load','wind','solar']]].notna().all(axis=1);bad=set(f.loc[~present,'delivery_date']);keep=~f.delivery_date.isin(bad);f=f.loc[keep].reset_index(drop=True);official=official.loc[keep].reset_index(drop=True)
    official.to_parquet(ROOT/'admitted_next_day_inputs.parquet',index=False)
    (ROOT/'coverage.json').write_text(json.dumps(dict(products=coverage,matched_days=int(f.delivery_date.nunique()),matched_hours=len(f),days=[str(x.date()) for x in f.delivery_date.unique()],availability='Original posting + assumed 5 minute receipt delay, maximum3hour forecast age. Original version archives, not certified historical receipt tape.',semantic_limit='Wind/solar STWPF/STPPF represent uncurtailed potential, unlike our realized-output forecasts.',status='No ERCOT forecast training panel in2023/24. Substitution into frozen own-forecast models only; not an ERCOT-trained winner claim.'),indent=2)+'\n')
    if f.empty:raise ValueError('No matched published-forecast days')
    rules=json.loads((OUT/'selected_rules.json').read_text());base=pd.read_parquet(OUT/'prices_calendar_features.parquet');full=pd.read_parquet(OUT/'panel.parquet');base=base.set_axis(full.delivery_start_utc).reindex(f.delivery_start_utc).reset_index(drop=True)
    rows=[];acc=[]
    for mode in ['price_only','own','ercot_load','ercot_load_wind_solar']:
      g=f if mode in ['own','price_only'] else replace_inputs(f,official,mode)
      phys=physical_features(g,'RT');x=base.copy() if mode=='price_only' else pd.concat([base,phys.drop(columns=list(phys.filter(like='calendar_')))],axis=1)
      group='prices_calendar' if mode=='price_only' else 'plus_supply_buffer'
      if mode!='price_only':
       for c in ['supply_buffer_gw','supply_buffer_fraction','buffer_below_5_gw']:x['planning_'+c]=g[c].to_numpy()
      for model in MODELS:
       folder=OUT/'models'/f'{group}__{model}';pred={}
       for target in ['rt','spread']:
        bundle=joblib.load(folder/f'{target}.joblib');dx=x[bundle['features']]
        if model in ['ann','rnn','lstm']:pred[target]=cached_neural(dx,g.delivery_date,pd.Series(False,index=g.index),g.rt_price_usd_mwh,model,folder/f'{target}.npz')
        else:pred[target]=bundle['model'].predict(dx)
       z=g[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy();z['predicted_rt']=pred['rt'];z['predicted_spread']=pred['spread'];z=z.loc[z.hour_ending.between(7,22)];acc.append(dict(input_mode=mode,model=model,**score(z)))
       rule=next(r['rule'] for r in rules if r['group']==group and r['model']==model and r['style']=='hourly');sides={}
       for side in ['buy','sell']:
        o,_=auction_replay(z,rule[side]['threshold'],side=side)
        if not rule[side]['enabled']:o[['order_mw','filled_mw']]=0.
        sides[side]=o
       orders=combine_orders(sides['buy'],sides['sell']);o,d=account_replay(orders,cost=1.)
       dest=ROOT/'checks';dest.mkdir(exist_ok=True);o.to_parquet(dest/f'{mode}__{model}_orders.parquet',index=False);d.to_csv(dest/f'{mode}__{model}_daily.csv',index=False)
       rows.append(dict(input_mode=mode,model=model,**metrics(d),**daily_sharpe(d,capital=10000000.)))
      print('Native forecast diagnostic',mode,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'substitution_strategy_metrics.csv',index=False);pd.DataFrame(acc).to_csv(ROOT/'substitution_forecast_metrics.csv',index=False)

if __name__=='__main__':run()
