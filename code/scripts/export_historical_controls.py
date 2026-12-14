"""Save parameter bundles for the cheap mathematical controls."""
import json
import torch,joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.arima.model import ARIMA
from powerforecast.trading_physical_history import OUT,masks,WINDOWS
if __name__=='__main__':
 design=json.loads((OUT/'model_grid_design.json').read_text());key=design['input_version'];f=pd.read_parquet(OUT/'price_panel.parquet');x=pd.read_parquet(OUT/'inputs_prices_calendar.parquet');cal=x.filter(like='calendar_');f['spread_target']=f.rt_price_usd_mwh-f.da_actual;d=f.groupby('delivery_date').agg(rt=('rt_price_usd_mwh','mean'),spread=('spread_target','mean')).asfreq('D');rows=[]
 for year in range(2011,2027):
  for window in WINDOWS:
   tr,va,te=masks(f,year,window);folder=OUT/f'models/{key}/{year}/{window}/prices_calendar';folder.mkdir(parents=True,exist_ok=True);start=f.loc[tr].delivery_date.min();end=f.loc[tr].delivery_date.max()
   for target,y in [('rt',f.rt_price_usd_mwh),('spread',f.spread_target)]:
    path=folder/f'fourier_ols_{target}.joblib'
    if not path.exists():fit=LinearRegression().fit(cal.loc[tr],y.loc[tr]);joblib.dump(dict(model=fit,features=list(cal),training_start=str(start),training_end=str(end)),path)
    for name,order in [('ar1',(1,0,0)),('arma11',(1,0,1))]:
     path=folder/f'{name}_{target}_params.joblib'
     if path.exists():bundle=joblib.load(path)
     else:
      fit=ARIMA(d[target].loc[start:end],order=order,trend='c').fit();bundle=dict(params=fit.params,order=order,training_start=str(start),training_end=str(end),converged=bool(fit.mle_retvals.get('converged',True)),forecast='Two state transitions from the completedD-2dailymean');joblib.dump(bundle,path)
     rows.append(dict(year=year,window=window,target=target,model=name,converged=bundle['converged']))
   (folder/'fixed_control_definitions.json').write_text(json.dumps(dict(median='Same delivery-hour median from27 pastdaysstartingD-2; RT and RTminusDAmedians differenced',combinations=dict(combined_mean='Equal mean of9native model forecasts',combined_median='Median of9native forecasts'),model_order=['ols','ridge','elastic_net','random_forest','lightgbm','xgboost','ann','rnn','lstm']),indent=2))
  print('Exported control parameters',year,flush=True)
 pd.DataFrame(rows).to_csv(OUT/'classical_convergence.csv',index=False)
