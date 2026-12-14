"""Fit AR controls to the peak block they forecast, preserving earlier versions.

--prepare saves past-only parameters/predictions without changing in-flightjobs.
--apply runs afteroriginalgrid/accountsstop and updates only AR control rows.
"""
from pathlib import Path
import json,sys,shutil
import torch,joblib
import pandas as pd,numpy as np
from statsmodels.tsa.arima.model import ARIMA
from powerforecast.trading_physical_history import OUT,WINDOWS,masks,weekday_controls
from powerforecast.trading_walkforward import two_step_state_prediction
P=OUT/'peak_ar_control_revision'

def prepare():
 P.mkdir(exist_ok=True);f=pd.read_parquet(OUT/'price_panel.parquet');f['spread_target']=f.rt_price_usd_mwh-f.da_actual;d=f.loc[f.hour_ending.between(7,22)].groupby('delivery_date').agg(rt=('rt_price_usd_mwh','mean'),spread=('spread_target','mean')).asfreq('D');records=[]
 for year in range(2011,2027):
  for window in WINDOWS:
   tr,va,te=masks(f,year,window);start=f.loc[tr].delivery_date.min();end=f.loc[tr].delivery_date.max();dest=P/str(year)/window;dest.mkdir(parents=True,exist_ok=True)
   for name,order in [('ar1',(1,0,0)),('arma11',(1,0,1))]:
    frames=f.loc[va|te,['delivery_start_utc','delivery_date']].copy()
    for target in ['rt','spread']:
     path=dest/f'{name}_{target}_params.joblib'
     if path.exists():b=joblib.load(path);params=b['params']
     else:
      fit=ARIMA(d[target].loc[start:end],order=order,trend='c').fit();b=dict(params=fit.params,order=order,training_start=str(start),training_end=str(end),converged=bool(fit.mle_retvals.get('converged',True)),target='Daily16hourpeakRTmean' if target=='rt' else 'Daily16hourpeakRTminusDAmean',forecast='Two transitions from filteredD-2state; flat forecast overpeakcurve');params=fit.params;joblib.dump(b,path)
     y=d[target].loc[start:];filtered=ARIMA(y,order=order,trend='c').filter(params);mapping={}
     for day in frames.delivery_date.unique():
      ix=y.index.get_indexer([pd.Timestamp(day)-pd.Timedelta(days=2)])[0];mapping[day]=two_step_state_prediction(filtered,ix)
     frames['predicted_'+target]=frames.delivery_date.map(mapping);records.append(dict(year=year,window=window,model=name,target=target,converged=b['converged']))
    frames.to_parquet(dest/f'{name}_predictions.parquet',index=False)
  print('PeakARprepared',year,flush=True)
 pd.DataFrame(records).to_csv(P/'convergence.csv',index=False)

def apply():
 design=json.loads((OUT/'model_grid_design.json').read_text());key=design['input_version'];f=pd.read_parquet(OUT/'price_panel.parquet');medians=weekday_controls(f)
 for year in range(2011,2027):
  for window in WINDOWS:
   dest=P/str(year)/window;folder=OUT/f'models/{key}/{year}/{window}/prices_calendar';p=folder/'predictions.parquet';data=pd.read_parquet(p)
   backup=folder/'predictions_before_peak_ar_revision.parquet'
   if not backup.exists():shutil.copyfile(p,backup)
   for name in ['ar1','arma11']:
    pred=pd.read_parquet(dest/f'{name}_predictions.parquet').set_index('delivery_start_utc');take=data.model.eq(name)
    for target in ['rt','spread']:
     data.loc[take,'predicted_'+target]=pred['predicted_'+target].reindex(data.loc[take,'delivery_start_utc']).to_numpy()
     targetfile=folder/f'{name}_{target}_params.joblib';old=targetfile.with_name(targetfile.stem+'_whole_day_original.joblib')
     if targetfile.exists() and not old.exists():shutil.copyfile(targetfile,old)
     shutil.copyfile(dest/targetfile.name,targetfile)
   data=data.loc[~data.model.isin(list(medians))].copy();ids=data.loc[data.model.eq('ar1')].drop(columns='model').copy();extra=[]
   for name,targets in medians.items():
    z=ids.copy();z['model']=name
    for target in ['rt','spread']:
     lookup=pd.Series(targets[target],index=pd.DatetimeIndex(f.delivery_start_utc));z['predicted_'+target]=lookup.reindex(z.delivery_start_utc).to_numpy()
    assert np.isfinite(z[['predicted_rt','predicted_spread']]).all().all();extra.append(z)
   data=pd.concat([data,*extra],ignore_index=True);data.to_parquet(p,index=False);audit=json.loads((folder/'audit.json').read_text());audit['models']=17;audit['peak_ar_revision']=True;(folder/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 status=pd.read_csv(OUT/'model_run_status.csv');status.loc[status.group.eq('prices_calendar'),'models']=17;status.to_csv(OUT/'model_run_status.csv',index=False);design['controls']=['recent_hour_median','median_weekday4','median_weekday_full','fourier_ols','ar1','arma11'];(OUT/'model_grid_design.json').write_text(json.dumps(design,indent=2)+'\n')
 shutil.copyfile(P/'convergence.csv',OUT/'classical_convergence.csv')
 (OUT/'peak_ar_revision.json').write_text(json.dumps(dict(reason='AR/ARMA targets aredailyRTpeakmean andpeakspread, notfull24hmean. Dailycontrolsremainflatacross16peakhours. Originalversionsretained.',parameters='Past-only fit, filteredD-2information, nofuturestate/smoothing.'),indent=2)+'\n')
 print('AppliedpeakARcontrols',flush=True)

if __name__=='__main__':
 if '--apply' in sys.argv:apply()
 else:prepare()
