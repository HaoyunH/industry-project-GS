"""Update today's final RT peak index using only published quarter prices.

This is an index valuation study; contract-specific trading deadlines apply.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from .trading_ensemble import FAMILIES
BASE=Path(__file__).resolve().parents[2];OUT=BASE/'output/trading_intraday_average'
NAMES=['recent','ridge','lightgbm','ols_seasonal','ols_dynamic','elastic_net','random_forest','lightgbm_calendar_price','lightgbm_planning','xgboost','ann','rnn','lstm','ar1','arma11']


def panels():
    val=pd.read_csv(BASE/'output/next_day_trading/hourly_forecasts.csv',parse_dates=['delivery_date','delivery_start_utc','issue_at_utc'])
    val=val.loc[val.delivery_date.dt.year.eq(2024)].copy()
    expanded=pd.read_parquet(BASE/'output/trading_model_expansion/forecast_predictions.parquet')
    for name in NAMES:
        if name in ['recent','ridge','lightgbm']:continue
        d=expanded.loc[expanded.model.eq(name),['delivery_start_utc','predicted_rt']].rename(columns={'predicted_rt':name+'_rt'})
        val=val.merge(d,on='delivery_start_utc',how='left',validate='one_to_one')
    test=pd.read_parquet(BASE/'output/trading_physical_2026/all_model_predictions.parquet')
    test=test.loc[test.hour_ending.between(7,22)].copy()
    for f in [val,test]:
        f['family_mean_rt']=pd.concat([f[[n+'_rt' for n in names]].mean(axis=1) for names in FAMILIES.values()],axis=1).mean(axis=1)
        f['all_mean_rt']=f[[n+'_rt' for n in NAMES]].mean(axis=1)
        f['robust_median_rt']=f[[n+'_rt' for n in NAMES]].median(axis=1)
    prices=[]
    for year in [2024,2025]:
        d=pd.read_parquet(BASE/f'output/rt15/prices_{year}.parquet');prices.append(d.set_index('delivery_start_utc').price)
    d=pd.read_parquet(BASE/'output/trading_latest/rt_source_prices.parquet');prices.append(d.set_index('delivery_start_utc').price)
    truth=pd.concat(prices).sort_index()
    manifest=json.loads((BASE/'output/trading_latest/source_manifest.json').read_text())
    original={str(r['document']['DocID']) for r in manifest['sources'] if r['kind']=='rt' and r['role'].startswith('original')}
    pub=d.loc[d.document_id.astype(str).isin(original)].set_index('delivery_start_utc').published_at_utc
    delays=(pub-pub.index-pd.Timedelta(minutes=15)).dt.total_seconds()/60
    audit=dict(records=len(delays),publisher_delay_minutes=delays.describe().to_dict(),exact_record_dates=[str(pub.index.min()),str(pub.index.max())],
          receipt='Publication plus2minute assumed polling/receipt allowance; not measured desk latency',history='Else end-of-quarter plus15minute assumed total availability; separate5/30minute sensitivity')
    return val,test,truth,pub,audit


def snapshots(base,actual,quarter,lag_minutes,pub=None,coefficient=0.,half_life=4):
    availability=quarter+pd.Timedelta(minutes=15+lag_minutes)
    exact=0
    if pub is not None:
        p=pub.reindex(quarter)
        keep=p.notna().to_numpy();v=availability.to_numpy().copy();v[keep]=(pd.DatetimeIndex(p[keep])+pd.Timedelta(minutes=2)).to_numpy();availability=pd.DatetimeIndex(v);exact=int(keep.sum())
    clocks=availability.sort_values().unique()
    if not (availability>=quarter+pd.Timedelta(minutes=15)).all():raise ValueError('Settlement published before interval ended')
    rows=[];n=len(actual);full_mean=float(actual.mean())
    for issue in clocks:
        known=np.asarray(availability<=issue);unknown=~known
        if not unknown.any():continue # Fully realized index has no forecasting task left.
        j=np.flatnonzero(known)[-1]
        release=(actual[known].sum()+base[unknown].sum())/n
        residual=actual[j]-base[j]
        correction=coefficient*residual*np.exp(-np.maximum(np.flatnonzero(unknown)-j,0)*np.log(2)/half_life)
        revised=(actual[known].sum()+(base[unknown]+correction).sum())/n
        remaining=float(np.mean(actual[unknown]));pred_remaining=float(np.mean(base[unknown]+correction))
        rows.append(dict(issue_at_utc=issue,known_quarters=int(known.sum()),unknown_quarters=int(unknown.sum()),target_final_average=full_mean,
             frozen_average=float(base.mean()),published_replacement_average=float(release),revised_average=float(revised),remaining_actual_average=remaining,
             remaining_predicted_average=pred_remaining,remaining_interval_mae=float(np.abs(base[unknown]+correction-actual[unknown]).mean()),exact_publication_quarters=exact))
    return rows


def run():
    OUT.mkdir(exist_ok=True,parents=True);val,test,truth,pub,audit=panels();(OUT/'publication_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    names=NAMES+['family_mean','all_mean','robust_median'];selected=[];outputs=[]
    for name in names:
        candidates=[]
        for coefficient in [0.,.25,.5,1.]:
            for half_life in ([4] if coefficient==0 else [2,4,8]):
                errors=[]
                for day,g in val.groupby('delivery_date'):
                    g=g.sort_values('delivery_start_utc');quarter=pd.date_range(g.delivery_start_utc.min(),periods=64,freq='15min')
                    actual=truth.reindex(quarter).to_numpy();base=np.repeat(g[name+'_rt'].to_numpy(),4)
                    if len(base)!=64 or not np.isfinite(actual).all():continue
                    s=snapshots(base,actual,quarter,15,coefficient=coefficient,half_life=half_life)
                    errors.extend(abs(r['revised_average']-r['target_final_average']) for r in s)
                candidates.append((float(np.mean(errors)),coefficient,half_life))
        error,coefficient,half_life=min(candidates,key=lambda r:(r[0],r[1],r[2]));selected.append(dict(model=name,coefficient=coefficient,half_life_quarters=half_life,validation_final_index_mae=error))
        for lag in [5,15,30]:
            for day,g in test.groupby('delivery_date'):
                g=g.sort_values('delivery_start_utc');quarter=pd.date_range(g.delivery_start_utc.min(),periods=64,freq='15min')
                actual=truth.reindex(quarter).to_numpy();base=np.repeat(g[name+'_rt'].to_numpy(),4)
                if len(base)!=64 or not np.isfinite(actual).all():continue
                for r in snapshots(base,actual,quarter,lag,pub=pub,coefficient=coefficient,half_life=half_life):
                    outputs.append(dict(model=name,delivery_date=day,assumed_lag_minutes=lag,**r))
        pd.DataFrame(selected).to_csv(OUT/'validation_selected_revision.csv',index=False)
        print('Updated same-day index',name,coefficient,half_life,flush=True)
    f=pd.DataFrame(outputs);f.to_parquet(OUT/'index_updates.parquet',index=False)
    f['year']=f.delivery_date.dt.year
    f['known_fraction_bucket']=pd.cut(f.known_quarters,[0,16,32,48,63],labels=['1–16 known','17–32 known','33–48 known','49–63 known'])
    summaries=[]
    for keys,g in f.groupby(['model','year','assumed_lag_minutes','known_fraction_bucket'],observed=True):
        for method,col in [('frozen','frozen_average'),('published_replacement','published_replacement_average'),('revised','revised_average')]:
            summaries.append(dict(zip(['model','year','assumed_lag_minutes','known_fraction_bucket'],keys),method=method,snapshots=len(g),
                 final_index_mae=float((g[col]-g.target_final_average).abs().mean()),remaining_mean_mae=float((g.remaining_predicted_average-g.remaining_actual_average).abs().mean()) if method=='revised' else np.nan,
                 remaining_interval_mae=float(g.remaining_interval_mae.mean()) if method=='revised' else np.nan,
                 mean_unknown_fraction=float((g.unknown_quarters/64).mean())))
    pd.DataFrame(summaries).to_csv(OUT/'metrics.csv',index=False)
    (OUT/'contract.json').write_text(json.dumps(dict(target='Final RT peak index:64quarter prices HE07–22',training='Frozen2023 base models;2024 selects residual correction',testing='Same matched2025/26 source days as physical comparison',
      algorithm='Published quarters enter realized sum. Forecast only unknown quarters. Residual correction decays over unknown horizon; one update per report receipt.',
      leakage='Never use a quarter before its declared availability; final fully realized snapshot excluded from forecast metrics.',
      scope='Index valuation, not executed futures or an intraday DA order. Quarterly final/revised archives and lag assumptions are not certified original receipt tapes.'),indent=2)+'\n')

if __name__=='__main__':run()
