"""Daily peak-price valuation at delivery-day 02:00, not a prior-day auction.

Compare levels/day changes/week changes and explicit Monday-average features.
All delivery-day RT target prices are excluded from inputs. Cleared delivery-day
DA is available by this later cutoff; hence no DA-auction trading PnL is claimed.
"""
from pathlib import Path
import json
import torch
from torch import nn
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression,Ridge,ElasticNet
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from statsmodels.tsa.stattools import adfuller,kpss,acf,pacf
from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
from statsmodels.tsa.arima.model import ARIMA
from .benchmark import features

BASE=Path(__file__).resolve().parents[2];OUT=BASE/'output/trading_daily_valuation'


def daily_data():
    f=pd.read_parquet(BASE/'output/trading_walkforward/price_panel.parquet')
    f['hour']=f.hour_ending-1
    g=f.groupby('delivery_date')
    target=f.loc[f.hour_ending.between(7,22)].groupby('delivery_date').rt_price_usd_mwh.mean()
    full=g.rt_price_usd_mwh.mean();grid=pd.date_range(target.index.min(),target.index.max(),freq='D')
    y=target.reindex(grid);allmean=full.reindex(grid)
    rt=f.pivot_table(index='delivery_date',columns='hour_ending',values='rt_price_usd_mwh',aggfunc='mean').reindex(grid)
    da=f.pivot_table(index='delivery_date',columns='hour_ending',values='da_actual',aggfunc='mean').reindex(grid)
    x=pd.DataFrame(index=grid)
    for lag in [1,2,7,14]:
        for hour in range(1,25):x[f'rt_lag{lag}_he{hour}']=rt[hour].shift(lag)
    # These are the prior day's cleared DA prices for the delivery day; valid at D02, not D-1 09.
    for hour in range(1,25):x[f'cleared_delivery_da_he{hour}']=da[hour]
    for window in [7,28]:
        x[f'past_{window}day_rt_median']=y.shift(1).rolling(window).median()
        x[f'past_{window}day_rt_std']=y.shift(1).rolling(window).std()
    for name,value in [('weekday',grid.dayofweek),('month',grid.month)]:
        for v in sorted(set(value)):x[f'calendar_{name}_{v}']=(value==v).astype(float)
    for k in range(1,5):
        phase=2*np.pi*k*(grid.dayofyear-1)/365.2425
        x[f'calendar_annual_sin{k}']=np.sin(phase);x[f'calendar_annual_cos{k}']=np.cos(phase)
    physical=[]
    for p in [BASE/'code/reports/market_regimes_extended/model_inputs.parquet',BASE/'output/trading_physical_2026/physical_inputs_2026.parquet']:
        a=pd.read_parquet(p);ok=pd.Series(True,index=a.index)
        for col in ['component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc','capacity_available_at_utc']:
            if col in a:ok &= pd.to_datetime(a[col],utc=True).le(a.issue_at_utc)
        a=a.loc[ok].drop_duplicates('delivery_start_utc')
        cols=[c for c in ['forecast_load_mw','forecast_wind_mw','forecast_solar_mw','forecast_net_load_mw','supply_buffer_gw','temperature_DFW','temperature_Houston'] if c in a]
        physical.append(a.groupby('delivery_date')[cols].mean())
    ph=pd.concat(physical).groupby(level=0).last()
    for c in ph:x[c]=ph[c].reindex(grid)
    x['explicit_previous_day_mean24']=allmean.shift(1)
    x['explicit_previous_day_peakmean']=y.shift(1)
    ids=pd.DataFrame({'delivery_date':grid,'issue_at_utc':grid.tz_localize('America/Chicago').tz_convert('UTC')+pd.Timedelta(hours=2),
                      'target_peak_rt':y.to_numpy(),'target_24h_rt':allmean.to_numpy(),'anchor_day':y.shift(1).to_numpy(),'anchor_week':y.shift(7).to_numpy()})
    # Localize 02:00 explicitly; spring-forward nonexistent 02:00 becomes 03:00.
    ids['issue_at_utc']=(grid+pd.Timedelta(hours=2)).tz_localize('America/Chicago',nonexistent='shift_forward',ambiguous=False).tz_convert('UTC')
    keep=grid.year>=2023
    return ids.loc[keep].reset_index(drop=True),x.loc[keep].reset_index(drop=True),y


class DailyNet(nn.Module):
    def __init__(self,width,kind):
        super().__init__();self.kind=kind
        self.rnn=nn.LSTM(width,24,batch_first=True) if kind=='lstm' else nn.RNN(width,24,batch_first=True) if kind=='rnn' else None
        self.head=nn.Linear(24,1) if self.rnn else nn.Sequential(nn.Linear(width,48),nn.ReLU(),nn.Linear(48,24),nn.ReLU(),nn.Linear(24,1))
    def forward(self,z):return self.head(self.rnn(z)[0][:,-1,:] if self.rnn else z[:,-1,:])[:,0]


def net_fit_predict(x,y,train,kind,path):
    if path.with_suffix('.joblib').exists() and path.with_suffix('.npz').exists():
        saved=joblib.load(path.with_suffix('.joblib'));z=saved['scaler'].transform(saved['imputer'].transform(x[saved['features']])).clip(-10,10).astype(np.float32)
        seq=np.stack([z[np.maximum(np.arange(i-13,i+1),0)] for i in range(len(z))]);model=DailyNet(z.shape[1],kind)
        with np.load(path.with_suffix('.npz')) as weights:model.load_state_dict({k:torch.tensor(weights[k]) for k in weights.files})
        model.eval();torch.set_num_threads(1)
        with torch.no_grad():return model(torch.tensor(seq)).numpy()*saved['target_scale']+saved['target_mean']
    imputer=SimpleImputer(add_indicator=True).fit(x.loc[train]);scaler=StandardScaler().fit(imputer.transform(x.loc[train]))
    z=scaler.transform(imputer.transform(x)).clip(-10,10).astype(np.float32)
    seq=np.stack([z[np.maximum(np.arange(i-13,i+1),0)] for i in range(len(z))])
    ym=float(y.loc[train].mean());ys=max(float(y.loc[train].std()),1.)
    yy=((y.to_numpy()-ym)/ys).astype(np.float32);permitted=np.flatnonzero(train.to_numpy()&np.isfinite(yy))
    torch.set_num_threads(1);torch.manual_seed(17);rng=np.random.default_rng(17)
    model=DailyNet(z.shape[1],kind);optimizer=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    tensor=torch.tensor(seq);truth=torch.tensor(yy)
    for _ in range(400):
        ix=rng.choice(permitted,size=min(32,len(permitted)),replace=False);optimizer.zero_grad()
        loss=(model(tensor[ix])-truth[ix]).square().mean();loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    model.eval()
    with torch.no_grad():p=model(tensor).numpy()*ys+ym
    joblib.dump(dict(imputer=imputer,scaler=scaler,features=list(x),target_mean=ym,target_scale=ys,kind=kind,steps=400),path.with_suffix('.joblib'))
    np.savez_compressed(path.with_suffix('.npz'),**{k:v.detach().numpy() for k,v in model.state_dict().items()})
    return p


def run():
    OUT.mkdir(parents=True,exist_ok=True);models=OUT/'models';models.mkdir(exist_ok=True)
    ids,x,series=daily_data();ids.to_parquet(OUT/'daily_contract.parquet',index=False);x.to_parquet(OUT/'features.parquet',index=False)
    good=ids[['target_peak_rt','anchor_day','anchor_week']].notna().all(axis=1)
    train=ids.delivery_date.dt.year.eq(2023)&good;val=ids.delivery_date.dt.year.eq(2024)&good;test=ids.delivery_date.dt.year.ge(2025)&good
    diagnostics=[]
    for transform,s in [('levels',series.loc['2023'].dropna()),('daily_difference',series.diff().loc['2023'].dropna()),('weekly_difference',series.diff(7).loc['2023'].dropna())]:
        for regression in ['c','ct']:
            a=adfuller(s,maxlag=14,autolag='AIC',regression=regression);k=kpss(s,regression=regression,nlags='auto')
            diagnostics.append(dict(transform=transform,deterministic=regression,adf_stat=a[0],adf_p=a[1],adf_lag=a[2],kpss_stat=k[0],kpss_p=k[1],kpss_lag=k[2]))
    pd.DataFrame(diagnostics).to_csv(OUT/'training_stationarity.csv',index=False)
    correlations=[]
    for transform,s in [('levels',series.loc['2023'].dropna()),('daily_difference',series.diff().loc['2023'].dropna()),('weekly_difference',series.diff(7).loc['2023'].dropna())]:
        for lag,a,p in zip(range(29),acf(s,nlags=28),pacf(s,nlags=28,method='ywm')):correlations.append(dict(transform=transform,lag=lag,acf=a,pacf=p))
    pd.DataFrame(correlations).to_csv(OUT/'training_acf_pacf.csv',index=False)
    predictions=[];scores=[];residuals=[]
    for use_mean in [False,True]:
        dx=x.copy() if use_mean else x.drop(columns=[c for c in x if c.startswith('explicit_previous')])
        for transform,anchor in [('levels',np.zeros(len(ids))),('daily_difference',ids.anchor_day.to_numpy()),('weekly_difference',ids.anchor_week.to_numpy())]:
            target=ids.target_peak_rt-pd.Series(anchor)
            candidates={
              'ols':LinearRegression(),'ridge':Ridge(alpha=100.),'elastic_net':ElasticNet(alpha=.25,l1_ratio=.5,max_iter=10000),
              'random_forest':RandomForestRegressor(n_estimators=150,min_samples_leaf=15,max_features=.8,n_jobs=2,random_state=17),
              'lightgbm':LGBMRegressor(n_estimators=200,num_leaves=7,min_child_samples=30,reg_lambda=20,learning_rate=.035,n_jobs=1,verbosity=-1,random_state=17),
              'xgboost':XGBRegressor(n_estimators=200,max_depth=2,min_child_weight=20,reg_lambda=20,learning_rate=.035,n_jobs=1,random_state=17)}
            for name in [*candidates,'ann','rnn','lstm']:
                label=f'{name}_{transform}_monmean{int(use_mean)}';path=models/label
                if name in candidates:
                    if path.with_suffix('.joblib').exists():model=joblib.load(path.with_suffix('.joblib'))['model']
                    else:
                        model=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),clone(candidates[name]))
                        model.fit(dx.loc[train],target.loc[train])
                    p=model.predict(dx)+anchor
                    joblib.dump(dict(model=model,features=list(dx),transform=transform),path.with_suffix('.joblib'))
                else:p=net_fit_predict(dx,target,train,name,path)+anchor
                selected=ids.loc[val,'target_peak_rt'].to_numpy();errors=selected-p[val]
                width=max(float(np.quantile(np.abs(errors),.8)),.01)
                for year,gidx in ids.loc[test].groupby(ids.delivery_date.dt.year).groups.items():
                    actual=ids.loc[gidx,'target_peak_rt'].to_numpy();point=p[gidx];error=point-actual
                    scores.append(dict(model=name,transform=transform,explicit_monday_average=use_mean,year=int(year),days=len(gidx),mae=float(np.abs(error).mean()),rmse=float(np.sqrt((error**2).mean())),bias=float(error.mean()),validation_mae=float(np.abs(errors).mean()),quote_halfwidth=width,band_coverage=float((np.abs(error)<=width).mean()),
                        pnl_status='Not scored: D02 forecast occurs after the DA auction; no executable futures quote tape'))
                save=ids.loc[val|test,['delivery_date','issue_at_utc','target_peak_rt']].copy();save['prediction']=p[val|test];save['model']=name;save['transform']=transform;save['explicit_monday_average']=use_mean;save['proposed_bid']=save.prediction-width;save['proposed_ask']=save.prediction+width
                predictions.append(save)
                e=pd.Series(errors)
                lb=acorr_ljungbox(e,lags=[7,14],return_df=True);arch=het_arch(e,nlags=7)
                residuals.append(dict(label=label,validation_ljungbox_p7=float(lb.loc[7,'lb_pvalue']),validation_ljungbox_p14=float(lb.loc[14,'lb_pvalue']),validation_arch_lm_p=float(arch[1])))
            pd.DataFrame(scores).to_csv(OUT/'metrics.csv',index=False)
            pd.concat(predictions,ignore_index=True).to_parquet(OUT/'predictions.parquet',index=False)
            pd.DataFrame(residuals).to_csv(OUT/'validation_residual_checks.csv',index=False)
            print('Completed daily valuation',transform,'explicit Monday mean',use_mean,flush=True)
    (OUT/'contract.json').write_text(json.dumps(dict(target='North Hub RT mean over HE07–22',issue='Delivery-day 02:00 Central; spring DST 03:00',training='2023',validation='2024',testing='2025 and2026 throughDec3, already inspected',
        feature_ablation='Both variants include Monday hourly RT prices. Adding explicit Monday full-day/peak means changes representation, not the information set.',
        transforms='Levels, subtract completed Monday peak mean then add it back, subtract previous week peak mean then add it back',
        publication='Monday RT completed by D01 under end+1h allowance, DA curve assumed published prior13:30. Final archives retain revision-vintage limitations.',
        trade_limit='Daily final-index forecasts and proposed bands only. No counterparty fills or DA-auction PnL at this cutoff.'),indent=2)+'\n')
    print(pd.DataFrame(scores).sort_values(['year','mae']).groupby('year').head(6).to_string(index=False),flush=True)

if __name__=='__main__':run()
