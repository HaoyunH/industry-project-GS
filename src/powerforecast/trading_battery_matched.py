"""Fleet-rating ablation on identical admitted rows; never future dispatch."""
import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .trading_model_expansion import OUT,BASE,fit_neural
from .storage import attach_battery_power,battery_ledger
from .next_day_trading import auction_replay,statistics,THRESHOLDS
from .hourly_price_challengers import archive_series


def run():
    f=pd.read_parquet(BASE/'code/reports/market_regimes_extended/model_inputs.parquet').sort_values('delivery_start_utc').reset_index(drop=True)
    good=pd.Series(True,index=f.index)
    for col in ['component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc']:
        good &= pd.to_datetime(f[col],utc=True).le(f.issue_at_utc)
    f=f.loc[good&f.delivery_date.dt.year.lt(2026)].reset_index(drop=True)
    saved=pd.read_parquet(OUT/'features.parquet')
    if not saved.delivery_start_utc.equals(f.delivery_start_utc):raise ValueError('Feature frame alignment changed')
    x=saved.drop(columns=['delivery_start_utc','issue_at_utc'])
    f=attach_battery_power(f,battery_ledger())
    valid=f.battery_power_mw.notna()&f.battery_available_at_utc.le(f.issue_at_utc)
    valid &= valid.groupby(f.delivery_date).transform('all')
    train=f.delivery_date.dt.year.eq(2023)&valid
    if train.sum()<500:raise ValueError('Too little matched battery training coverage')
    rt,da=archive_series(BASE/'output/rt15')
    f['rt_price_usd_mwh']=rt.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    f['da_actual']=da.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    ids=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
    records=[];choices=[]
    for name in ['ridge','lightgbm','lstm']:
        for include in [False,True]:
            design=x.copy()
            if include:design['published_battery_fleet_gw']=f.battery_power_mw/1000.
            model_name=name+('_fleet_matched' if include else '_no_fleet_matched')
            pair={}
            for target,y in [('rt',f.rt_price_usd_mwh),('spread',f.rt_price_usd_mwh-f.da_actual)]:
                if name=='lstm':
                    pair[target]=fit_neural(design,y,f.delivery_date,train,name,OUT/f'{model_name}_{target}.npz')
                else:
                    estimator=(Ridge(alpha=100.) if name=='ridge' else LGBMRegressor(objective='regression',
                        num_leaves=11,n_estimators=200,min_child_samples=100,learning_rate=.035,
                        reg_lambda=20,n_jobs=1,random_state=17,verbosity=-1))
                    model=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),estimator)
                    model.fit(design.loc[train],y.loc[train]);pair[target]=model.predict(design)
                    joblib.dump(dict(model=model,features=list(design),train_rows=int(train.sum())),OUT/f'{model_name}_{target}.joblib')
            for side in ['buy','sell']:
                label=('sell_' if side=='sell' else '')+model_name
                h=ids.loc[valid&f.delivery_date.dt.year.ge(2024)&f.hour_ending.between(7,22)].copy()
                h['predicted_rt']=pair['rt'][h.index];h['predicted_spread']=pair['spread'][h.index]
                val=h.loc[h.delivery_date.dt.year.eq(2024)]
                options=[]
                for threshold in THRESHOLDS:
                    _,daily=auction_replay(val,threshold,side=side);options.append((daily.net_pnl.sum(),threshold))
                threshold=max(options,key=lambda t:(t[0],t[1]))[1]
                choices.append(dict(model=label,threshold=threshold,validation_net=float(max(options)[0])))
                for year in [2024,2025]:
                    ledger,daily=auction_replay(h.loc[h.delivery_date.dt.year.eq(year)],threshold,side=side)
                    ledger.to_csv(OUT/f'{label}_{year}_orders.csv',index=False)
                    daily.to_csv(OUT/f'{label}_{year}_daily.csv',index=False)
                    records.append(dict(model=label,year=year,threshold=threshold,**statistics(daily)))
            print('Fitted matched fleet ablation',model_name,flush=True)
    m=pd.read_csv(OUT/'model_metrics.csv')
    m=m.loc[~m.model.str.contains('_matched')]
    pd.concat([m,pd.DataFrame(records)]).to_csv(OUT/'model_metrics.csv',index=False)
    manifest=json.loads((OUT/'run.json').read_text())
    manifest['thresholds']=[t for t in manifest['thresholds'] if '_matched' not in t['model']]+choices
    manifest['battery_matched_cohort']=dict(train_rows=int(train.sum()),train_days=int(f.loc[train,'delivery_date'].nunique()),
        train_unique_fleet_ratings=int(f.loc[train,'battery_power_mw'].nunique()),
        start=str(f.loc[train,'delivery_date'].min()),end=str(f.loc[train,'delivery_date'].max()),
        feature='Published installed battery fleet MW; not observed charge/discharge or state of charge.',
        warning='Only 31 source-admitted training days and one unique fleet rating. Fleet effect is unidentifiable. Exclude matched-cohort models from the primary model/sizing ranking; neural differences reflect extrapolation and architecture initialization, not learned battery value.')
    (OUT/'run.json').write_text(json.dumps(manifest,indent=2))
    audit=json.loads((OUT/'feature_audit.json').read_text())
    for row in audit:
        if row['group']=='battery fleet rating':
            row['admitted']='diagnostic only; rejected from primary ranking'
            row['train_unique_fleet_ratings']=int(f.loc[train,'battery_power_mw'].nunique())
            row['limit']='31 days and one unique rating: battery effect unidentifiable. Retain matched base/fleet diagnostics; do not interpret neural extrapolation as battery benefit or harm.'
    (OUT/'feature_audit.json').write_text(json.dumps(audit,indent=2))
    print(pd.DataFrame(records).loc[lambda z:z.year.eq(2025),['model','net_pnl','worst_day']].to_string(index=False))


if __name__=='__main__':run()
