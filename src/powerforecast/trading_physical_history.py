"""Annual, matched long-history price versus delayed-physical comparison."""
from pathlib import Path
import json,hashlib,os
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
import torch,joblib
import numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import shutil
from statsmodels.tsa.arima.model import ARIMA
from .benchmark import features
from .hourly_price_challengers import market_features,recent_shape
from .trading_physical_comparison import estimator,MODELS,score
from .trading_walkforward import cached_neural,select_margins,two_step_state_prediction
from .next_day_trading import auction_replay
from .trading_two_sided import combine_orders
from .trading_daily_quotes import quote_orders,WIDTHS
from .trading_quote_account import account_replay
from .trading_sizing import metrics
from .trading_jump_sizing import hit_statistics
from .trading_performance import daily_sharpe
B=Path(__file__).resolve().parents[2];OUT=B/'output/trading_physical_history';GROUPS=['prices_calendar','physical_seasonal','physical_seasonal_history'];WINDOWS=['expanding','rolling_3y']

def masks(f,year,window):
    ready=pd.DatetimeIndex(f.delivery_date+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    te=f.delivery_date.dt.year.eq(year)
    if year==2011:
      va=f.delivery_date.between('2010-12-17','2010-12-30');tr=f.delivery_date.lt('2010-12-16')
    else:
      va=f.delivery_date.dt.year.eq(year-1);tr=f.delivery_date.dt.year.le(year-2)
      if window=='rolling_3y':tr &=f.delivery_date.dt.year.ge(year-4)
    tr &=ready<=f.loc[va,'issue_at_utc'].min();va &=ready<=f.loc[te,'issue_at_utc'].min()
    if not (tr.any() and va.any() and te.any()):raise ValueError('Insufficient history')
    assert ready[tr].max()<=pd.DatetimeIndex(f.loc[va,'issue_at_utc']).min()
    assert ready[va].max()<=pd.DatetimeIndex(f.loc[te,'issue_at_utc']).min()
    return tr,va,te


def prepare():
    f=pd.read_parquet(OUT/'price_panel.parquet');rt=f.set_index('delivery_start_utc').rt_price_usd_mwh;da=f.set_index('delivery_start_utc').da_actual
    x=pd.concat([pd.DataFrame(features(f,'fourier'),columns=['calendar_'+str(i) for i in range(20)]),market_features(f,rt,da),recent_shape(f,rt,da)],axis=1)
    ph=pd.read_parquet(OUT/'physical_features.parquet');forecast=[c for c in ph if not c.startswith('historical_49d_')]
    xs=[x,pd.concat([x,ph[forecast]],axis=1),pd.concat([x,ph],axis=1)]
    for group,d in zip(GROUPS,xs):d.to_parquet(OUT/f'inputs_{group}.parquet',index=False)
    revision=hashlib.sha256((OUT/'price_panel.parquet').read_bytes()+(OUT/'physical_features.parquet').read_bytes()).hexdigest()[:12]
    previous=OUT/'model_grid_design.json';key=json.loads(previous.read_text())['input_version'] if previous.exists() else revision
    (OUT/'model_grid_design.json').write_text(json.dumps(dict(input_version=key,input_data_revision=revision,forest_config='bounded_v2:64trees,depth8,max_features0.5,max_samples0.7,minleaf40,2threads',years=list(range(2011,2027)),windows=WINDOWS,groups=GROUPS,models=MODELS,controls=['recent_hour_median','median_weekday4','median_weekday_full','fourier_ols','ar1','arma11'],combinations=['combined_mean','combined_median'],neural_steps=400,training='Annual nested chronological training/validation/test with label purge.2011 initial calibration uses15 December2010training days and14validationdays;2012has30initialtrainingdays; earlyresults flagged provisional.',test='2011–Dec3,2026. All December2010 comparable prices used as training/history; no full2010return fabricated.',features='See data_contract.json. No future actuals, ERCOT vintages or unavailable weather are imputed as known.',policies='Hourly direction plus limits, and daily-average quotes. Prior validation selects buffers, then test. Each variant runs one continuous10m account. Results0and1cost hold recordedpositionsfixed.'),indent=2)+'\n')
    return key


def weekday_controls(f):
    # Collapse repeated local hours before shifting: never use the first
    # occurrence of today's fallback hour to forecast its second occurrence.
    daily=f.groupby(['delivery_date','hour_ending']).agg(rt=('rt_price_usd_mwh','mean'),da=('da_actual','mean')).reset_index();result={}
    for name,window in [('median_weekday4',4),('median_weekday_full',None)]:
      forecasts={}
      for target in ['rt','da']:
        z=daily.groupby([daily.delivery_date.dt.dayofweek,daily.hour_ending])[target].transform(lambda v:v.shift(1).rolling(window,min_periods=1).median() if window else v.shift(1).expanding(min_periods=1).median());lookup=daily[['delivery_date','hour_ending']].assign(value=z);forecasts[target]=f[['delivery_date','hour_ending']].merge(lookup,on=['delivery_date','hour_ending'],how='left',validate='many_to_one').value.to_numpy()
      result[name]={'rt':forecasts['rt'],'spread':forecasts['rt']-forecasts['da']}
    return result


def classical(f,tr,order,outdir=None,name=None):
    d=f.loc[f.hour_ending.between(7,22)].groupby('delivery_date').agg(rt=('rt_price_usd_mwh','mean'),spread=('spread_target','mean'));grid=pd.date_range(d.index.min(),d.index.max());ans={}
    for target in ['rt','spread']:
      y=d[target].reindex(grid);end=f.loc[tr,'delivery_date'].max();start=f.loc[tr,'delivery_date'].min();initial=y.loc[start:end]
      fit=ARIMA(initial,order=order,trend='c').fit()
      if outdir is not None:joblib.dump(dict(params=fit.params,order=order,training_start=str(start),training_end=str(end),target='Dailypeakmean',converged=bool(fit.mle_retvals.get('converged',True))),outdir/f'{name}_{target}_params.joblib')
      filtered=ARIMA(y.loc[start:],order=order,trend='c').filter(fit.params);gindex=y.loc[start:].index
      mapping={}
      for day in d.index:
       ix=gindex.get_indexer([day-pd.Timedelta(days=2)])[0]
       mapping[day]=two_step_state_prediction(filtered,ix) if ix>=0 else np.nan
      ans[target]=f.delivery_date.map(mapping).to_numpy()
    return ans


def worker(task):
    year,window,group,key=task;folder=OUT/'models'/key/str(year)/window/group;folder.mkdir(parents=True,exist_ok=True);done=folder/'predictions.parquet';auditpath=folder/'audit.json'
    if done.exists() and auditpath.exists():
      old=json.loads(auditpath.read_text())
      if old.get('forest_config_version')=='bounded_v2':return old
    f=pd.read_parquet(OUT/'price_panel.parquet');x=pd.read_parquet(OUT/f'inputs_{group}.parquet');tr,va,te=masks(f,year,window);subset=tr|va|te;g=f.loc[subset].reset_index(drop=True);dx=x.loc[subset].reset_index(drop=True);train=tr.loc[subset].reset_index(drop=True);valid=va.loc[subset].reset_index(drop=True);test=te.loc[subset].reset_index(drop=True);g['spread_target']=g.rt_price_usd_mwh-g.da_actual;pred={}
    for model in MODELS:
      pair={}
      for target,yy in [('rt',g.rt_price_usd_mwh),('spread',g.spread_target)]:
       path=folder/f'{model}_{target}.joblib'
       if model in ['ann','rnn','lstm']:pair[target]=cached_neural(dx,g.delivery_date,train,yy,model,folder/f'{model}_{target}.npz')
       else:
        saved=joblib.load(path) if path.exists() else None
        if model=='random_forest' and saved is not None and saved.get('forest_config_version')!='bounded_v2':
         archive=path.with_name(path.stem+'_original_unbounded.joblib')
         if not archive.exists():shutil.copyfile(path,archive)
         saved=None
        if saved is not None:fit=saved['model']
        else:
         est=RandomForestRegressor(n_estimators=64,max_depth=8,min_samples_leaf=40,max_features=.5,max_samples=.7,n_jobs=2,random_state=17) if model=='random_forest' else estimator(model)
         fit=make_pipeline(SimpleImputer(add_indicator=True),StandardScaler(),est);fit.fit(dx.loc[train],yy.loc[train]);joblib.dump(dict(model=fit,forest_config_version='bounded_v2' if model=='random_forest' else None,features=list(dx),year=year,window=window,group=group,training_end=str(g.loc[train].delivery_date.max())),path)
        pair[target]=fit.predict(dx)
      pred[model]=pair
    for how in ['mean','median']:
      agg=np.mean if how=='mean' else np.median;pred['combined_'+how]={target:agg(np.array([pred[m][target] for m in MODELS]),axis=0) for target in ['rt','spread']}
    if group=='prices_calendar':
      pred['recent_hour_median']={'rt':dx.market_rt_hour_27d_median.to_numpy(),'spread':(dx.market_rt_hour_27d_median-dx.market_da_hour_27d_median).to_numpy()}
      for control,values in weekday_controls(f).items():pred[control]={t:v[subset.to_numpy()] for t,v in values.items()}
      pred['fourier_ols']={}
      for target,yy in [('rt',g.rt_price_usd_mwh),('spread',g.spread_target)]:
        fit=LinearRegression().fit(dx.loc[train].filter(like='calendar_'),yy.loc[train]);pred['fourier_ols'][target]=fit.predict(dx.filter(like='calendar_'));joblib.dump(dict(model=fit,features=list(dx.filter(like='calendar_'))),folder/f'fourier_ols_{target}.joblib')
      full=f.copy();full['spread_target']=full.rt_price_usd_mwh-full.da_actual
      for order,name in [((1,0,0),'ar1'),((1,0,1),'arma11')]:pred[name]={t:v[subset.to_numpy()] for t,v in classical(full,tr,order,folder,name).items()}
    chunks=[]
    for model,pair in pred.items():
      z=g.loc[valid|test,['delivery_date','delivery_start_utc','issue_at_utc','hour_ending','rt_price_usd_mwh','da_actual']].copy();z['predicted_rt']=pair['rt'][(valid|test).to_numpy()];z['predicted_spread']=pair['spread'][(valid|test).to_numpy()];z['split']=np.where(test.loc[valid|test],'test','validation');z['model']=model
      if not np.isfinite(z[['predicted_rt','predicted_spread']]).all().all():raise ValueError(f'Nonfinite {year}/{window}/{group}/{model}')
      chunks.append(z)
    pd.concat(chunks,ignore_index=True).to_parquet(done,index=False)
    record=dict(year=year,window=window,group=group,status='done',forest_config_version='bounded_v2',train_days=g.loc[train].delivery_date.nunique(),validation_days=g.loc[valid].delivery_date.nunique(),test_days=g.loc[test].delivery_date.nunique(),train_start=str(g.loc[train].delivery_date.min().date()),train_end=str(g.loc[train].delivery_date.max().date()),validation_start=str(g.loc[valid].delivery_date.min().date()),validation_end=str(g.loc[valid].delivery_date.max().date()),models=len(pred),initial_calibration=year<=2012)
    auditpath.write_text(json.dumps(record,indent=2)+'\n');return record


def forecast():
    key=prepare();tasks=[(y,w,g,key) for y in range(2011,2027) for w in WINDOWS for g in GROUPS];records=[]
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
      future={pool.submit(worker,t):t for t in tasks}
      for job in as_completed(future):
       task=future[job]
       try:r=job.result()
       except Exception as e:r=dict(year=task[0],window=task[1],group=task[2],status='failed',error=str(e))
       records.append(r);pd.DataFrame(records).to_csv(OUT/'model_run_status.csv',index=False);print(json.dumps(r),flush=True)
    if any(r['status']!='done' for r in records):raise RuntimeError('Some historical model jobs failed; inspect model_run_status.csv')
    evaluate()


def evaluate_task(task):
    window,group,model,key=task
    files=[OUT/f'models/{key}/{year}/{window}/{group}/predictions.parquet' for year in range(2011,2027)]
    data=pd.concat([pd.read_parquet(p,filters=[('model','==',model)]).assign(test_year=int(p.parents[2].name)) for p in files],ignore_index=True)
    f=pd.read_parquet(OUT/'price_panel.parquet');raw=f.loc[f.hour_ending.between(7,22),['delivery_date','delivery_start_utc','hour_ending','rt_price_usd_mwh','da_actual']];parts={'hourly':[],'daily_average':[]};accuracy=[];choices=[];strategy=[]
    for year,z in data.groupby('test_year'):
      valid=z.loc[z.split.eq('validation')&z.hour_ending.between(7,22)];test=z.loc[z.split.eq('test')&z.hour_ending.between(7,22)];daily_target=test.groupby('delivery_date')[['predicted_rt','rt_price_usd_mwh']].mean();daily_error=daily_target.predicted_rt-daily_target.rt_price_usd_mwh;accuracy.append(dict(window=window,group=group,model=model,year=int(year),daily_peak_mae=float(daily_error.abs().mean()),daily_peak_rmse=float(np.sqrt((daily_error**2).mean())),daily_peak_bias=float(daily_error.mean()),**score(test)))
      selected,_=select_margins(valid);sides={}
      for side in ['buy','sell']:
        o,_=auction_replay(test,selected[side]['threshold'],side=side,manage_account=False)
        if not selected[side]['enabled']:o[['order_mw','filled_mw']]=0.
        sides[side]=o
      parts['hourly'].append(combine_orders(sides['buy'],sides['sell']));choices.append(dict(window=window,group=group,model=model,year=int(year),style='hourly',rule=selected))
      def daily(v):return v.groupby('delivery_date').agg(issue_at_utc=('issue_at_utc','first'),predicted_peak=('predicted_rt','mean')).reset_index()
      options=[]
      for width in WIDTHS:
        _,d=account_replay(quote_orders(daily(valid),raw,width),symmetric=True,cost=1.);options.append((float(d.net_pnl.sum()),width))
      best,width=max(options,key=lambda t:(t[0],t[1]));parts['daily_average'].append(quote_orders(daily(test),raw,width,best>0));choices.append(dict(window=window,group=group,model=model,year=int(year),style='daily_average',rule=dict(width=width,enabled=best>0,validation_pnl=best)))
    folder=OUT/f'ledgers/{window}/{group}/{model}';folder.mkdir(parents=True,exist_ok=True)
    for style,orders in parts.items():
      o,d=account_replay(pd.concat(orders,ignore_index=True),cost=1.,symmetric=style=='daily_average');o.to_parquet(folder/f'{style}_orders.parquet',index=False);d.to_csv(folder/f'{style}_daily.csv',index=False)
      for cost in [0.,1.]:
        dc=d.copy();dc.net_pnl=dc.gross_pnl-cost*dc.filled_mwh;oc=o.copy();oc.sized_net_pnl=oc.sized_filled_mw*(oc.rt_price_usd_mwh-oc.da_actual)-cost*oc.sized_filled_mw.abs()
        for year,dy in [(0,dc),*list(dc.groupby(dc.delivery_date.dt.year))]:
          oy=oc if year==0 else oc.loc[oc.delivery_date.dt.year.eq(year)];strategy.append(dict(window=window,group=group,model=model,style=style,year=int(year),cost=cost,**metrics(dy),**{k:v for k,v in hit_statistics(dy,oy).items() if k!='net_pnl'},**daily_sharpe(dy,capital=10000000.)))
    return strategy,accuracy,choices


def evaluate():
    design=json.loads((OUT/'model_grid_design.json').read_text());key=design['input_version'];strategy=[];accuracy=[];choices=[];tasks=[]
    for w in WINDOWS:
      for g in design.get('groups',GROUPS):
        names=MODELS+['combined_mean','combined_median']+(['recent_hour_median','median_weekday4','median_weekday_full','fourier_ols','ar1','arma11'] if g=='prices_calendar' else [])
        tasks.extend((w,g,m,key) for m in names)
    with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as pool:
      future={pool.submit(evaluate_task,t):t for t in tasks}
      for job in as_completed(future):
        s,a,c=job.result();strategy.extend(s);accuracy.extend(a);choices.extend(c)
        pd.DataFrame(strategy).sort_values(['window','group','model','style','cost','year']).to_csv(OUT/'strategy_metrics.csv',index=False);pd.DataFrame(accuracy).sort_values(['window','group','model','year']).to_csv(OUT/'forecast_metrics.csv',index=False);(OUT/'selected_rules.json').write_text(json.dumps(choices,indent=2)+'\n');print('Evaluated',*future[job][:3],flush=True)

if __name__=='__main__':
    import sys
    if '--evaluate-only' in sys.argv:evaluate()
    else:forecast()
