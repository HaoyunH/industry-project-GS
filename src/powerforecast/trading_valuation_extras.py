"""Classical controls and combinations for the later daily valuation study."""
import json
import torch,joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge,LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.stattools import adfuller,kpss
from .trading_daily_valuation import OUT,daily_data


def run():
    ids,x,series=daily_data();original=pd.read_parquet(OUT/'predictions.parquet')
    keep_models=['ols','ridge','elastic_net','random_forest','lightgbm','xgboost','ann','rnn','lstm']
    original=original.loc[original.model.isin(keep_models)]
    rows=[original];metrics=pd.read_csv(OUT/'metrics.csv');metrics=metrics.loc[metrics.model.isin(keep_models)]
    good=ids[['target_peak_rt','anchor_day','anchor_week']].notna().all(axis=1)
    train=ids.delivery_date.dt.year.eq(2023)&good;val=ids.delivery_date.dt.year.eq(2024)&good;test=ids.delivery_date.dt.year.ge(2025)&good
    scored=val|test;controls={}
    controls['last_completed_day']=ids.anchor_day.to_numpy();controls['previous_week']=ids.anchor_week.to_numpy()
    controls['weekday_median_4weeks']=ids.delivery_date.map(series.groupby(series.index.dayofweek).transform(lambda z:z.shift().rolling(4,min_periods=1).median())).to_numpy()
    controls['weekday_median_full']=ids.delivery_date.map(series.groupby(series.index.dayofweek).transform(lambda z:z.shift().expanding().median())).to_numpy()
    cal=x.filter(like='calendar_');model=LinearRegression().fit(cal.loc[train],ids.loc[train,'target_peak_rt'])
    controls['ols_fourier_calendar']=model.predict(cal);joblib.dump(dict(model=model,features=list(cal)),OUT/'models/ols_fourier_calendar.joblib')
    base=series.loc['2023':].asfreq('D')
    for name,order,seasonal in [('ar1',(1,0,0),None),('arma11',(1,0,1),None),('arima111',(1,1,1),None),('sarima_weekly',(1,0,0),(0,1,1,7))]:
        y=base.loc['2023']
        if seasonal:
            fit=SARIMAX(y,order=order,seasonal_order=seasonal,trend='n').fit(disp=False,maxiter=150)
            applied=SARIMAX(base,order=order,seasonal_order=seasonal,trend='n').filter(fit.params)
        else:
            trend='t' if order[1] else 'c';fit=ARIMA(y,order=order,trend=trend).fit()
            applied=ARIMA(base,order=order,trend=trend).filter(fit.params)
        controls[name]=pd.Series(applied.forecasts[0],index=base.index).reindex(ids.delivery_date).to_numpy()
        joblib.dump(dict(params=fit.params,order=order,seasonal_order=seasonal,training='2023',information='Filtered state ends previous delivery day; one-step forecast at D02'),OUT/f'models/{name}.joblib')
    def package(name,p,transform='levels',explicit=False,validation_mask=val):
        error=ids.loc[validation_mask,'target_peak_rt'].to_numpy()-p[validation_mask];width=max(float(np.quantile(np.abs(error),.8)),.01)
        scores=[]
        for year,ix in ids.loc[test].groupby(ids.delivery_date.dt.year).groups.items():
            err=p[ix]-ids.loc[ix,'target_peak_rt'].to_numpy()
            scores.append(dict(model=name,transform=transform,explicit_monday_average=explicit,year=int(year),days=len(ix),mae=float(np.abs(err).mean()),rmse=float(np.sqrt((err**2).mean())),bias=float(err.mean()),validation_mae=float(np.abs(error).mean()),quote_halfwidth=width,band_coverage=float((np.abs(err)<=width).mean()),pnl_status='Valuation only; no executable futures quote tape or D02 DA-auction entry'))
        out=ids.loc[scored,['delivery_date','issue_at_utc','target_peak_rt']].copy();out['prediction']=p[scored];out['model']=name;out['transform']=transform;out['explicit_monday_average']=explicit;out['proposed_bid']=out.prediction-width;out['proposed_ask']=out.prediction+width
        rows.append(out);return pd.DataFrame(scores)
    for name,p in controls.items():metrics=pd.concat([metrics,package(name,p)],ignore_index=True)
    for (transform,explicit),g in original.groupby(['transform','explicit_monday_average']):
        wide=g.pivot(index='delivery_date',columns='model',values='prediction').reindex(ids.delivery_date)
        forecasts={'combined_mean':wide.mean(axis=1).to_numpy(),'combined_median':wide.median(axis=1).to_numpy()}
        meta=train.to_numpy() # overwritten below; base models' training predictions are never meta-fit.
        meta=val.to_numpy()&(ids.delivery_date.dt.month.le(6)).to_numpy()
        later=val&(ids.delivery_date.dt.month.ge(7))
        stack=make_pipeline(StandardScaler(),Ridge(alpha=100.))
        stack.fit(wide.loc[meta],ids.loc[meta,'target_peak_rt']);forecast=np.full(len(ids),np.nan)
        permitted=wide.notna().all(axis=1).to_numpy();forecast[permitted]=stack.predict(wide.loc[permitted])
        forecasts['combined_stack']=forecast
        joblib.dump(dict(model=stack,features=list(wide),training='2024 Jan–Jun out-of-training base predictions'),OUT/f'models/stack_{transform}_{int(explicit)}.joblib')
        for name,p in forecasts.items():metrics=pd.concat([metrics,package(name,p,transform,explicit,later if name=='combined_stack' else val)],ignore_index=True)
    allpred=pd.concat(rows,ignore_index=True);allpred.to_parquet(OUT/'predictions.parquet',index=False)
    metrics.to_csv(OUT/'metrics.csv',index=False)
    selected=metrics.sort_values('validation_mae').drop_duplicates(['model','explicit_monday_average','year'])
    selected.to_csv(OUT/'validation_selected_metrics.csv',index=False)
    residual=ids.loc[train,'target_peak_rt'].to_numpy()-controls['ols_fourier_calendar'][train]
    stats=[]
    for regression in ['c','ct']:
        a=adfuller(residual,maxlag=14,autolag='AIC',regression=regression);k=kpss(residual,regression=regression,nlags='auto')
        stats.append(dict(transform='calendar_residual',deterministic=regression,adf_stat=a[0],adf_p=a[1],adf_lag=a[2],kpss_stat=k[0],kpss_p=k[1],kpss_lag=k[2]))
    stationarity=pd.read_csv(OUT/'training_stationarity.csv');stationarity=stationarity.loc[~stationarity['transform'].eq('calendar_residual')]
    pd.concat([stationarity,pd.DataFrame(stats)]).to_csv(OUT/'training_stationarity.csv',index=False)
    print(selected.sort_values(['year','mae']).groupby('year').head(6).to_string(index=False),flush=True)

if __name__=='__main__':run()
