"""Finite chronological grid: daily RT peak index, multiple horizons/windows.

Origin09Central -> delivery origin+H. Final archives, conservative declared
availability, no future actual load/weather or future DA in predictors.
"""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
import json,os
import torch
from torch import nn
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge,MultiTaskElasticNet
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

BASE=Path(__file__).resolve().parents[2];OUT=BASE/'output/trading_window_grid'
HORIZONS=[1,2,3,5,7,14,30]
WINDOWS={'rolling_1y':1,'rolling_3y':3,'rolling_5y':5,'expanding':None}
FAMILIES={'median':['median_recent28','median_weekday4','median_weekday_full'],
 'linear':['ols_calendar','ols_fourier','ols_dynamic','ridge','elastic_net'],
 'trees':['random_forest','lightgbm','xgboost'],'neural':['ann','rnn','lstm'],'classical':['ar1','arma11','arima111','sarima7']}


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    f=pd.read_parquet(BASE/'output/trading_walkforward/price_panel.parquet')
    peak=f.loc[f.hour_ending.between(7,22)].groupby('delivery_date').rt_price_usd_mwh.mean()
    whole=f.groupby('delivery_date').rt_price_usd_mwh.mean()
    grid=pd.date_range(peak.index.min(),peak.index.max(),freq='D');series=peak.reindex(grid)
    rt=f.pivot_table(index='delivery_date',columns='hour_ending',values='rt_price_usd_mwh',aggfunc='mean').reindex(grid)
    da=f.pivot_table(index='delivery_date',columns='hour_ending',values='da_actual',aggfunc='mean').reindex(grid)
    x=pd.DataFrame(index=grid)
    for lag in range(1,29):x[f'known_peak_lag_{lag}d']=series.shift(lag)
    for h in range(1,25):x[f'known_origin_day_da_he{h}']=da[h]
    for h in range(1,9):x[f'known_origin_rt_he{h}']=rt[h] # Latest hour ends08:00, extra1h before09 cutoff.
    x['known_previous_24h_average']=whole.reindex(grid).shift(1)
    for window in [7,28,90]:
        z=series.shift(1).rolling(window,min_periods=max(3,window//2));x[f'known_median_{window}d']=z.median();x[f'known_std_{window}d']=z.std()
    for horizon in HORIZONS:
        day=grid+pd.Timedelta(days=horizon);phase=2*np.pi*(day.dayofyear-1)/365.2425
        x[f'calendar_h{horizon}_year_sin']=np.sin(phase);x[f'calendar_h{horizon}_year_cos']=np.cos(phase)
        x[f'calendar_h{horizon}_weekday_sin']=np.sin(2*np.pi*day.dayofweek/7);x[f'calendar_h{horizon}_weekday_cos']=np.cos(2*np.pi*day.dayofweek/7)
        x[f'calendar_h{horizon}_weekend']=(day.dayofweek>=5).astype(float)
    for value in range(1,13):x[f'calendar_month_{value}']=(grid.month==value).astype(float)
    y=pd.DataFrame({str(h):series.reindex(grid+pd.Timedelta(days=h)).to_numpy() for h in HORIZONS},index=grid)
    # Past-only comparable-weekday controls, evaluated at the last completed origin day.
    baseline={}
    for name,window in [('median_weekday4',4),('median_weekday_full',None)]:
        weekday={}
        for w in range(7):
            s=series.loc[series.index.dayofweek==w].dropna()
            z=s.rolling(window,min_periods=1).median() if window else s.expanding().median()
            weekday[w]=z.reindex(grid-pd.Timedelta(days=1),method='ffill').to_numpy()
        baseline[name]=np.column_stack([np.array([weekday[w][i] for i,w in enumerate((grid+pd.Timedelta(days=h)).dayofweek)]) for h in HORIZONS])
    baseline['median_recent28']=np.repeat(series.shift(1).rolling(28,min_periods=7).median().to_numpy()[:,None],len(HORIZONS),axis=1)
    ids=pd.DataFrame({'origin_date':grid,'issue_at_utc':(grid+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC'),
        'anchor_last_complete_day':series.shift(1).to_numpy(),
        'latest_multihead_label_ready':(grid+pd.Timedelta(days=max(HORIZONS)+1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')})
    ids.to_parquet(OUT/'origins.parquet',index=False);x.reset_index(drop=True).to_parquet(OUT/'features.parquet',index=False);y.reset_index(drop=True).to_parquet(OUT/'targets.parquet',index=False)
    series.rename('peak_rt').rename_axis('delivery_date').reset_index().to_parquet(OUT/'daily_series.parquet',index=False)
    np.savez_compressed(OUT/'baselines.npz',**baseline)
    (OUT/'design.json').write_text(json.dumps(dict(horizons=HORIZONS,windows=WINDOWS,forms=['levels','change_from_last_completed_day'],
       evaluation='Origin years2012–2026,2012warmup; report by delivery year2013–2026. Actual targets available throughDec3,2026.',
       training='At each Jan1origin09 fit all heads only where latest30day target label is ready; shorter heads share the conservative31day sample purge.',
       information='Previous completed daily RT, origin-day early RT throughHE08, cleared origin-day DA, target calendar. No delivery-day RT or future DA/weather.',
       limit='Final/revised historical archives and declared publication-delay conventions, not a certified original receipt tape.'),indent=2)+'\n')


class MultiHorizonNet(nn.Module):
    def __init__(self,width,kind):
        super().__init__();self.kind=kind
        self.rnn=nn.LSTM(width,24,batch_first=True) if kind=='lstm' else nn.RNN(width,24,batch_first=True) if kind=='rnn' else None
        self.head=nn.Linear(24,len(HORIZONS)) if self.rnn else nn.Sequential(nn.Linear(width,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,len(HORIZONS)))
    def forward(self,x):return self.head(self.rnn(x)[0][:,-1,:] if self.rnn else x[:,-1,:])


def fit_net(x,y,train,test,kind,path):
    imputer=SimpleImputer(add_indicator=True).fit(x.loc[train]);scaler=StandardScaler().fit(imputer.transform(x.loc[train]))
    z=scaler.transform(imputer.transform(x)).clip(-10,10).astype(np.float32)
    seq=np.stack([z[np.maximum(np.arange(i-13,i+1),0)] for i in range(len(z))])
    ym=y[train].mean(axis=0);ys=np.maximum(y[train].std(axis=0),1.);target=((y-ym)/ys).astype(np.float32)
    torch.set_num_threads(1);torch.manual_seed(17);rng=np.random.default_rng(17);model=MultiHorizonNet(z.shape[1],kind)
    optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001);t=torch.tensor(seq);truth=torch.tensor(target)
    permitted=np.flatnonzero(train)
    for _ in range(200):
        batch=rng.choice(permitted,size=min(32,len(permitted)),replace=False);optimizer.zero_grad()
        loss=(model(t[batch])-truth[batch]).square().mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    model.eval()
    with torch.no_grad():pred=model(t[test]).numpy()*ys+ym
    joblib.dump(dict(imputer=imputer,scaler=scaler,features=list(x),mean=ym,scale=ys,kind=kind,horizons=HORIZONS,steps=200),path.with_suffix('.joblib'))
    np.savez_compressed(path.with_suffix('.npz'),**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return pred


def classical_prediction(series,origins,train_start,cutoff,name,path):
    last=(pd.Timestamp(cutoff).tz_convert('America/Chicago').tz_localize(None).normalize()-pd.Timedelta(days=1))
    y=series.loc[train_start:last];order={'ar1':(1,0,0),'arma11':(1,0,1),'arima111':(1,1,1),'sarima7':(1,0,0)}[name]
    if name=='sarima7':
        spec=dict(order=order,seasonal_order=(0,1,1,7),trend='n');fit=SARIMAX(y,**spec).fit(disp=False,maxiter=100)
        complete=series.loc[train_start:];applied=SARIMAX(complete,**spec).filter(fit.params)
    else:
        spec=dict(order=order,trend='n' if order[1] else 'c');fit=ARIMA(y,**spec).fit();complete=series.loc[train_start:];applied=ARIMA(complete,**spec).filter(fit.params)
    ssm=applied.model.ssm;T=ssm['transition'];T=T if T.ndim==2 else T[:,:,0]
    Z=ssm['design'];Z=Z if Z.ndim==2 else Z[:,:,0]
    c=ssm['state_intercept'];c=c if c.ndim==1 else c[:,0]
    d=ssm['obs_intercept'];d=d if d.ndim==1 else d[:,0]
    index=complete.index.get_indexer(pd.DatetimeIndex(origins)-pd.Timedelta(days=1))
    if (index<0).any():raise ValueError('No past classical state')
    states=applied.filtered_state[:,index];pred=[]
    for h in HORIZONS:
        steps=h+1;A=np.linalg.matrix_power(T,steps);b=np.zeros(len(c));power=np.eye(len(c))
        for _ in range(steps):b+=power@c;power=power@T
        pred.append((Z@(A@states+b[:,None])+d[:,None]).ravel())
    joblib.dump(dict(params=fit.params,spec=spec,converged=bool(fit.mle_retvals.get('converged',True)),last_training_label=str(last)),path)
    return np.column_stack(pred)


def worker(task):
    year,window,form=task;folder=OUT/f'models/{year}/{window}/{form}';folder.mkdir(parents=True,exist_ok=True)
    target=folder/'predictions.parquet'
    if target.exists() and (folder/'audit.json').exists():return dict(year=year,window=window,form=form,status='cached')
    ids=pd.read_parquet(OUT/'origins.parquet');x=pd.read_parquet(OUT/'features.parquet');targets=pd.read_parquet(OUT/'targets.parquet')
    origin=ids.origin_date;cutoff=pd.Timestamp(year,1,1,9).tz_localize('America/Chicago').tz_convert('UTC')
    years=WINDOWS[window];start=pd.Timestamp(max(2011,year-years) if years else 2011,1,1)
    train=origin.ge(start)&origin.dt.year.lt(year)&ids.latest_multihead_label_ready.le(cutoff)&targets.notna().all(axis=1)&ids.anchor_last_complete_day.notna()
    test=origin.dt.year.eq(year)&targets.notna().any(axis=1)
    if train.sum()<100 or not test.any():return dict(year=year,window=window,form=form,status='insufficient history')
    train=train.to_numpy();test=test.to_numpy();anchor=ids.anchor_last_complete_day.to_numpy()
    yy=targets.to_numpy();response=yy-anchor[:,None] if form=='change_from_last_completed_day' else yy
    prediction={};calendar=x.filter(like='calendar_')
    estimators={
      'ols_calendar':(calendar.filter(like='calendar_month_'),LinearRegression()),'ols_fourier':(calendar,LinearRegression()),'ols_dynamic':(x,LinearRegression()),
      'ridge':(x,Ridge(alpha=100.)),'elastic_net':(x,MultiTaskElasticNet(alpha=.25,l1_ratio=.5,max_iter=5000)),
      'random_forest':(x,RandomForestRegressor(n_estimators=100,min_samples_leaf=15,max_features=.8,n_jobs=1,random_state=17)),
      'lightgbm':(x,MultiOutputRegressor(LGBMRegressor(n_estimators=150,num_leaves=7,min_child_samples=30,learning_rate=.04,reg_lambda=20,n_jobs=1,verbosity=-1,random_state=17))),
      'xgboost':(x,MultiOutputRegressor(XGBRegressor(n_estimators=150,max_depth=2,min_child_weight=20,learning_rate=.04,reg_lambda=20,n_jobs=1,random_state=17)))}
    for name,(dx,estimator) in estimators.items():
        model=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),estimator);model.fit(dx.loc[train],response[train]);p=model.predict(dx.loc[test])
        prediction[name]=p+anchor[test,None] if form!='levels' else p
        joblib.dump(dict(model=model,features=list(dx),horizons=HORIZONS,form=form),folder/f'{name}.joblib')
    for name in ['ann','rnn','lstm']:
        p=fit_net(x,response,train,test,name,folder/name);prediction[name]=p+anchor[test,None] if form!='levels' else p
    with np.load(OUT/'baselines.npz') as baselines:
        for name in baselines.files:prediction[name]=baselines[name][test]
    series=pd.read_parquet(OUT/'daily_series.parquet').set_index('delivery_date').peak_rt.asfreq('D')
    for name in FAMILIES['classical']:prediction[name]=classical_prediction(series,origin.loc[test],start,cutoff,name,folder/f'{name}.joblib')
    prediction['combined_mean']=np.mean(list(prediction.values()),axis=0)
    prediction['combined_family_mean']=np.mean([np.mean([prediction[n] for n in group],axis=0) for group in FAMILIES.values()],axis=0)
    prediction['combined_median']=np.median([prediction[n] for n in sum(FAMILIES.values(),[])],axis=0)
    rows=[];test_ids=ids.loc[test].reset_index(drop=True);truth=yy[test]
    for name,p in prediction.items():
        for j,h in enumerate(HORIZONS):
            d=test_ids[['origin_date','issue_at_utc']].copy();d['delivery_date']=d.origin_date+pd.Timedelta(days=h)
            d['horizon_days']=h;d['model']=name;d['window']=window;d['form']=form;d['prediction']=p[:,j];d['actual']=truth[:,j]
            rows.append(d.loc[d.actual.notna()])
    result=pd.concat(rows,ignore_index=True)
    if not np.isfinite(result.prediction).all():raise ValueError('Nonfinite prediction')
    result.to_parquet(target,index=False)
    audit=dict(origin_year=year,window=window,form=form,train_start=str(origin.loc[train].min()),train_end=str(origin.loc[train].max()),
       latest_training_label_ready=str(ids.loc[train,'latest_multihead_label_ready'].max()),first_test_issue=str(test_ids.issue_at_utc.min()),
       training_origins=int(train.sum()),short_requested_history=bool(year-(start.year)<(years or 0)),test_origins=int(test.sum()),rows=len(result))
    (folder/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    return dict(year=year,window=window,form=form,status='done',training_origins=int(train.sum()))


def run():
    if not (OUT/'design.json').exists():prepare()
    tasks=[(year,window,form) for year in range(2012,2027) for window in WINDOWS for form in ['levels','change_from_last_completed_day']]
    results=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=multiprocessing.get_context('spawn')) as pool:
        pending={pool.submit(worker,t):t for t in tasks}
        for future in as_completed(pending):
            task=pending[future]
            try:r=future.result()
            except Exception as e:r=dict(year=task[0],window=task[1],form=task[2],status='failed',error=str(e))
            results.append(r);print(json.dumps(r),flush=True)
            pd.DataFrame(results).to_csv(OUT/'run_status.csv',index=False)
    if any(r['status']=='failed' for r in results):raise RuntimeError('Incomplete grid; see run_status.csv')

if __name__=='__main__':run()
