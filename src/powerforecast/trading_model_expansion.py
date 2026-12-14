"""Fit next-day trading challengers; preserves the original strategy results."""
from pathlib import Path
import importlib.util
import json
import torch
from torch import nn
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression,ElasticNet,Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from statsmodels.tsa.arima.model import ARIMA

from .next_day_trading import audit_inputs,auction_replay,statistics,THRESHOLDS
from .hourly_price_challengers import archive_series,market_features,physical_features,recent_shape
from .price_models import panel
from .trading_sizing import block_history

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_model_expansion'


class SequenceModel(nn.Module):
    def __init__(self,width,kind):
        super().__init__();self.kind=kind
        self.sequence=(nn.LSTM(width,32,batch_first=True) if kind=='lstm' else
                       nn.RNN(width,32,batch_first=True) if kind=='rnn' else None)
        self.head=(nn.Linear(32,1) if self.sequence else
                   nn.Sequential(nn.Linear(width,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1)))
    def forward(self,x):return self.head(self.sequence(x)[0] if self.sequence else x)[:,:,0]


def fit_neural(x,y,dates,train,kind,path):
    # Every future-known input for a delivery day is available at its issue.
    # Lagged-price features carry past history; no realized tomorrow labels do.
    imputer=SimpleImputer(add_indicator=True).fit(x.loc[train])
    z=imputer.transform(x);scaler=StandardScaler().fit(z[train])
    z=scaler.transform(z).clip(-10,10)
    mean,scale=float(y.loc[train].mean()),max(float(y.loc[train].std()),1.)
    values,valid=panel(z,dates)
    truth,_=panel(((y.to_numpy()-mean)/scale)[:,None],dates)
    membership,_=panel(train.to_numpy(dtype=float)[:,None],dates)
    permitted=valid&membership[:,:,0].astype(bool)
    permitted_days=np.flatnonzero(permitted.any(axis=1))
    torch.set_num_threads(1);torch.manual_seed(17);rng=np.random.default_rng(17)
    network=SequenceModel(z.shape[1],kind)
    optimizer=torch.optim.Adam(network.parameters(),lr=.001,weight_decay=.0001)
    tensor=torch.tensor(values);labels=torch.tensor(truth[:,:,0]);mask=torch.tensor(permitted)
    losses=[]
    for step in range(400):
        ix=rng.choice(permitted_days,size=min(32,len(permitted_days)),replace=False)
        optimizer.zero_grad();error=network(tensor[ix])-labels[ix]
        # Squared loss estimates the conditional mean needed for expected PnL.
        loss=error[mask[ix]].square().mean();loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(),1.);optimizer.step()
        if step%40==0:losses.append(dict(step=step,scaled_training_mse=float(loss.detach())))
    network.eval()
    with torch.no_grad():pred=network(tensor)[torch.tensor(valid)].numpy()*scale+mean
    np.savez_compressed(path,**{key:v.detach().numpy() for key,v in network.state_dict().items()})
    joblib.dump(dict(imputer=imputer,scaler=scaler,target_mean=mean,target_scale=scale,
        kind=kind,features=list(x),steps=400,sequence='future delivery day; 23/24/25 hours'),path.with_suffix('.joblib'))
    pd.DataFrame(losses).to_csv(path.with_suffix('.training.csv'),index=False)
    return pred


def fit_daily_ar(history,frame,order):
    """Frozen 2023 AR/ARMA parameters, filtered with completed daily data only."""
    result=np.empty(len(frame))
    base=history.copy().set_index('delivery_date').sort_index()
    for column,target in [('rt_mean','rt'),('spread_mean','spread')]:
        initial=base.loc[(base.index.year==2023),column].dropna()
        if len(initial)<100:raise ValueError('Insufficient AR training history')
        model=ARIMA(initial.to_numpy(),order=order,trend='c').fit()
        joblib.dump(dict(params=model.params,order=order,train_year=2023),OUT/f'arma{order[0]}{order[2]}_{target}.joblib')
        forecast=np.empty(len(frame))
        for day,g in frame.groupby('delivery_date',sort=True):
            issue=g.issue_at_utc.iloc[0]
            known=base.loc[(base.available_at_utc<=issue)&(base.index>=initial.index.min()),column].dropna()
            daily_index=pd.date_range(known.index.min(),known.index.max(),freq='D')
            series=known.reindex(daily_index).to_numpy()
            steps=int((pd.Timestamp(day)-daily_index[-1]).days)
            if steps<1:raise ValueError('AR model saw delivery-day labels')
            filt=ARIMA(series,order=order,trend='c').filter(model.params)
            forecast[g.index]=filt.forecast(steps)[-1]
        yield target,forecast


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(BASE/'code/reports/market_regimes_extended/model_inputs.parquet').sort_values('delivery_start_utc').reset_index(drop=True)
    good=pd.Series(True,index=f.index)
    for col in ['component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc']:
        good &= pd.to_datetime(f[col],utc=True).le(f.issue_at_utc)
    f=f.loc[good&f.delivery_date.dt.year.lt(2026)].reset_index(drop=True)
    audit_inputs(f)
    rt,da=archive_series(BASE/'output/rt15')
    f['rt_price_usd_mwh']=rt.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    f['da_actual']=da.reindex(pd.DatetimeIndex(f.delivery_start_utc)).to_numpy()
    if f[['rt_price_usd_mwh','da_actual']].isna().any().any():raise ValueError('Missing target labels')
    x=pd.concat([physical_features(f,'RT'),market_features(f,rt,da),recent_shape(f,rt,da)],axis=1)
    simple=[c for c in x if c.startswith(('calendar_','market_'))]
    enhanced=x.copy()
    for col in ['supply_buffer_gw','supply_buffer_fraction','buffer_below_5_gw']:
        enhanced['planning_'+col]=f[col]
    feature_audit=[dict(group='planning capacity',admitted=True,clock='capacity_available_at_utc',
        limit='Planning proxy; original historical revisions not fully certified.')]
    # Fleet rating audit: no imputation of a feature absent from the train year.
    from .storage import attach_battery_power,battery_ledger
    battery=attach_battery_power(f,battery_ledger())
    feature_audit.append(dict(group='battery fleet rating',admitted=False,
        train_2023_available_rows=int(battery.loc[f.delivery_date.dt.year.eq(2023),'battery_power_mw'].notna().sum()),
        evaluation_2025_available_rows=int(battery.loc[f.delivery_date.dt.year.eq(2025),'battery_power_mw'].notna().sum()),
        limit='No matched 2023 feature coverage; separate matched-cohort experiment required. Not simulated tomorrow dispatch.'))
    feature_audit.extend([dict(group=g,admitted=False,limit=l) for g,l in [
        ('live battery/outage/adequacy','Previously tested original reports cover late 2026, not a matched 2023–25 training/evaluation panel.'),
        ('news and flood/precipitation','No aligned original-publication panel certified for this next-day historical split.'),
        ('cleared tomorrow DA price','Unavailable at the previous-day 09:00 cutoff; excluded.'),
        ('15-minute SCED/RTD','Tomorrow live telemetry cannot enter yesterday\'s forecast.')]])
    (OUT/'feature_audit.json').write_text(json.dumps(feature_audit,indent=2))
    enhanced.assign(delivery_start_utc=f.delivery_start_utc,issue_at_utc=f.issue_at_utc).to_parquet(OUT/'features.parquet',index=False)
    train=f.delivery_date.dt.year.eq(2023)
    future=f.delivery_date.dt.year.ge(2024)
    y_rt=f.rt_price_usd_mwh;y_spread=y_rt-f.da_actual
    candidates={
        'ols_seasonal':(x.loc[:,[c for c in x if c.startswith('calendar_')]],LinearRegression()),
        'ols_dynamic':(x,LinearRegression()),
        'elastic_net':(enhanced,ElasticNet(alpha=.25,l1_ratio=.5,max_iter=30000)),
        'random_forest':(enhanced,RandomForestRegressor(n_estimators=150,min_samples_leaf=40,max_features=.8,n_jobs=1,random_state=17)),
        'lightgbm_calendar_price':(x[simple],LGBMRegressor(objective='regression',num_leaves=11,n_estimators=200,min_child_samples=100,learning_rate=.035,reg_lambda=20,random_state=17,verbosity=-1,n_jobs=1)),
        'lightgbm_planning':(enhanced,LGBMRegressor(objective='regression',num_leaves=11,n_estimators=200,min_child_samples=100,learning_rate=.035,reg_lambda=20,random_state=17,verbosity=-1,n_jobs=1)),
    }
    if importlib.util.find_spec('xgboost'):
        from xgboost import XGBRegressor
        candidates['xgboost']=(enhanced,XGBRegressor(n_estimators=200,max_depth=3,learning_rate=.035,min_child_weight=50,reg_lambda=20,n_jobs=1,random_state=17))
    from sklearn.base import clone
    forecasts={}
    ids=f[['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy()
    for name,(design,estimator) in candidates.items():
        pair={}
        for target,y in [('rt',y_rt),('spread',y_spread)]:
            model=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),clone(estimator))
            model.fit(design.loc[train],y.loc[train]);pair[target]=model.predict(design)
            joblib.dump(dict(model=model,features=list(design),train_year=2023),OUT/f'{name}_{target}.joblib')
        forecasts[name]=pair
        print('Fitted',name,flush=True)
    for kind in ['ann','rnn','lstm']:
        forecasts[kind]={target:fit_neural(enhanced,y,f.delivery_date,train,kind,OUT/f'{kind}_{target}.npz')
                         for target,y in [('rt',y_rt),('spread',y_spread)]}
        print('Fitted',kind,flush=True)
    hist=block_history()
    raw=pd.concat([rt.rename('rt'),da.rename('da')],axis=1).dropna()
    local=raw.index.tz_convert('America/Chicago');raw=raw.loc[(local.hour>=6)&(local.hour<22)].copy()
    local=raw.index.tz_convert('America/Chicago')
    raw['day']=local.tz_localize(None).normalize()
    mean=raw.groupby('day').agg(rt_mean=('rt','mean'),spread_mean=('da','mean'),n=('rt','size'))
    mean.spread_mean=mean.rt_mean-mean.spread_mean
    hist=hist.merge(mean.loc[mean.n.eq(16)].drop(columns='n'),left_on='delivery_date',right_index=True,validate='one_to_one')
    for order,name in [((1,0,0),'ar1'),((1,0,1),'arma11')]:
        forecasts[name]=dict(fit_daily_ar(hist,ids.loc[future].reset_index(drop=True),order))
        # Unlike tabular models these forecasts contain only future rows.
        for target in forecasts[name]:
            arr=np.full(len(f),np.nan);arr[future]=forecasts[name][target];forecasts[name][target]=arr
        print('Fitted',name,flush=True)
    results=[];choices=[];prediction_rows=[]
    for name,pair in forecasts.items():
        for side in ['buy','sell']:
            label=('sell_' if side=='sell' else '')+name
            h=ids.loc[future&f.hour_ending.between(7,22)].copy()
            h['predicted_rt']=pair['rt'][h.index]
            h['predicted_spread']=pair['spread'][h.index]
            c=h.groupby('delivery_date').size();h=h.loc[h.delivery_date.isin(c[c.eq(16)].index)]
            validation=h.loc[h.delivery_date.dt.year.eq(2024)]
            options=[]
            for threshold in THRESHOLDS:
                _,d=auction_replay(validation,threshold,side=side)
                options.append((d.net_pnl.sum(),threshold))
            threshold=max(options,key=lambda r:(r[0],r[1]))[1]
            choices.append(dict(model=label,threshold=threshold,validation_net=float(max(options)[0])))
            for year in [2024,2025]:
                ledger,daily=auction_replay(h.loc[h.delivery_date.dt.year.eq(year)],threshold,side=side)
                ledger.to_csv(OUT/f'{label}_{year}_orders.csv',index=False)
                daily.to_csv(OUT/f'{label}_{year}_daily.csv',index=False)
                results.append(dict(model=label,year=year,threshold=threshold,**statistics(daily)))
            prediction_rows.append(h.assign(model=label))
    pd.concat(prediction_rows).to_parquet(OUT/'forecast_predictions.parquet',index=False)
    pd.DataFrame(results).to_csv(OUT/'model_metrics.csv',index=False)
    (OUT/'run.json').write_text(json.dumps(dict(training='2023',selection='2024',evaluation='2025, previously researched; exploratory',
        thresholds=choices,models=list(forecasts),additional_inputs=feature_audit,
        neural='Future-day covariate sequence, historical price lags in features. No future actual prices. Fixed 400-step squared-loss fit.',
        ar_models='Frozen 2023 daily AR(1)/ARMA(1,1) parameters; filter with completed block observations available before issue. Missing days retained in filtering grid.'),indent=2))
    print(pd.DataFrame(results).loc[lambda z:z.year.eq(2025),['model','net_pnl','worst_day']].to_string(index=False))


if __name__=='__main__':run()
