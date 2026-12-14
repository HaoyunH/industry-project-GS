"""Audit the completed long-history comparison before presenting it."""
from pathlib import Path
import json,hashlib
import torch
import pandas as pd,numpy as np,joblib
from powerforecast.trading_physical_history import OUT,GROUPS,WINDOWS,MODELS,masks
if __name__=='__main__':
 f=pd.read_parquet(OUT/'price_panel.parquet');status=pd.read_csv(OUT/'model_run_status.csv');m=pd.read_csv(OUT/'strategy_metrics.csv');a=pd.read_csv(OUT/'forecast_metrics.csv');design=json.loads((OUT/'model_grid_design.json').read_text());key=design['input_version'];groups=design['groups'];assert len(status)==128 and status.status.eq('done').all() and status.forest_config_version.eq('bounded_v2').all();assert len(m)==6800 and len(a)==1600
 assert f.delivery_start_utc.is_unique and f.delivery_date.min()==pd.Timestamp('2010-12-01')
 ready=(f.delivery_date+pd.Timedelta(days=1,hours=9)).dt.tz_localize('America/Chicago').dt.tz_convert('UTC')
 for year in range(2011,2027):
  for window in WINDOWS:
   tr,va,te=masks(f,year,window);assert ready[tr].max()<=f.loc[va,'issue_at_utc'].min();assert ready[va].max()<=f.loc[te,'issue_at_utc'].min()
   reference=None
   for group in groups:
    folder=OUT/f'models/{key}/{year}/{window}/{group}';pred=pd.read_parquet(folder/'predictions.parquet');base=pred.loc[pred.model.eq('ols'),['delivery_start_utc','split','rt_price_usd_mwh','da_actual']].reset_index(drop=True)
    if reference is None:reference=base
    else:pd.testing.assert_frame_equal(reference,base)
    assert np.isfinite(pred[['predicted_rt','predicted_spread']]).all().all()
    for target in ['rt','spread']:
     weightdir=OUT/json.loads((folder/'MODEL_ALIAS.json').read_text())['parameter_directory'] if (folder/'MODEL_ALIAS.json').exists() else folder
     forest=joblib.load(weightdir/f'random_forest_{target}.joblib');assert forest['forest_config_version']=='bounded_v2';rf=forest['model'][-1];assert rf.n_estimators==64 and rf.max_depth==8 and rf.max_samples==.7
 price=pd.read_parquet(OUT/'inputs_prices_calendar.parquet')
 for group in groups[1:]:pd.testing.assert_frame_equal(price,pd.read_parquet(OUT/f'inputs_{group}.parquet')[list(price)])
 monthly=json.loads((OUT/'component_fold_audit.json').read_text());assert all(pd.Timestamp(r['max_available'])<=pd.Timestamp(r['first_issue']) for r in monthly)
 weather=pd.read_parquet(OUT/'historical_weather_admission.parquet')
 for c in ['model_init_utc','published_at_utc','available_at_utc']:assert pd.to_datetime(weather[c],utc=True).le(pd.to_datetime(weather.issue_at_utc,utc=True)).all()
 weather_audit=json.loads((OUT/'weather_component_audit.json').read_text());assert len(weather_audit)==15 and all(pd.Timestamp(r['latest_training_available'])<=pd.Timestamp(r['first_issue']) for r in weather_audit)
 assert a[['daily_peak_mae','daily_peak_rmse','daily_peak_bias']].notna().all().all()
 old=pd.read_parquet(OUT/'physical_features_before_latest_load.parquet');new=pd.read_parquet(OUT/'physical_features.parquet');pre=f.delivery_date.dt.year.lt(2026);pd.testing.assert_frame_equal(old.loc[pre],new.loc[pre])
 variants=m[['window','group','model']].drop_duplicates();assert len(variants)==100;days=set()
 for w,g,model in variants.itertuples(index=False,name=None):
  for style in ['hourly','daily_average']:
   folder=OUT/f'ledgers/{w}/{g}/{model}';d=pd.read_csv(folder/f'{style}_daily.csv',parse_dates=['delivery_date']);o=pd.read_parquet(folder/f'{style}_orders.parquet');days.add(len(d));assert not d.delivery_date.duplicated().any();assert np.allclose(d.net_pnl,d.gross_pnl-d.filled_mwh);assert np.allclose(o.sized_net_pnl,o.sized_filled_mw*(o.rt_price_usd_mwh-o.da_actual)-o.sized_filled_mw.abs());assert np.isin(o.sized_filled_mw,[-1,0,1]).all();
   if style=='hourly':assert o.proposal_only.all()
   assert np.isclose(d.net_pnl.sum(),o.sized_net_pnl.sum())
   rr=m[m.window.eq(w)&m.group.eq(g)&m.model.eq(model)&m['style'].eq(style)&m.year.eq(0)].set_index('cost');assert np.isclose(rr.loc[0.,'net_pnl']-rr.loc[1.,'net_pnl'],d.filled_mwh.sum());assert np.isclose(rr.loc[1.,'net_pnl'],d.net_pnl.sum())
 assert days=={5815}
 result=dict(status='passed',annual_group_window_jobs=128,fitted_model_input_versions_per_year_window=50,forecast_metric_rows=len(a),strategy_metric_rows=len(m),model_window_alternatives=100,scored_days_each=5815,years='2011–Dec3,2026; December2010initialhistory;2011/2012provisional',monthly_physical_model_folds=len(monthly),availability_limit='45day assumed physical publication delay; finalarchive revisions not historically certified',checks=['Archived weather clocks precede issue and all 15 upstream weather fits use available labels','Same price/target rows across physical groups','Training/validation label purges at every fold','Same prices/calendars within all physical variants','Identical boundedforestbudget all96jobs','No postcutoffphysicaltraininglabels under declaredlag','Latest2026load update leavesall pre2026physicalfeaturesunchanged','Fixedpositiongrossnetfeeparity','1MWmaximumintegerfills','Order and daily settlement cashflowparity'],sha256={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [OUT/'strategy_metrics.csv',OUT/'forecast_metrics.csv',OUT/'model_grid_design.json',OUT/'physical_features.parquet',OUT/'price_panel.parquet']})
 (OUT/'verification.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
