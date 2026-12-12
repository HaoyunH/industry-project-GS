"""Admit all saved2021+forecastweather and fit past-only physical corrections."""
from pathlib import Path
import json,hashlib
import torch,joblib
import pandas as pd,numpy as np
from lightgbm import LGBMRegressor
from powerforecast.trading_physical_history import OUT
from powerforecast.trading_physical_comparison import admissible_days
from powerforecast.benchmark import features
from powerforecast.physical_price import daylight
from powerforecast.renewable_weather import SITES
B=Path(__file__).resolve().parents[2];GROUP='physical_history_weather_2021'

def prepare():
 f=pd.read_parquet(OUT/'price_panel.parquet');parts=[];proof=[]
 for filename in ['hrrr_temperature_vintages.parquet','renewable_weather_vintages.parquet']:
  p=B/'code/data/feature_store'/filename;d=pd.read_parquet(p)
  for c in ['model_init_utc','published_at_utc','available_at_utc']:assert pd.to_datetime(d[c],utc=True).le(pd.to_datetime(d.issue_at_utc,utc=True)).all()
  d['column']=[('temperature_'+loc if feat.startswith('temperature') else feat+'_'+loc) for feat,loc in zip(d.feature,d.location)];d=d.sort_values('available_at_utc').drop_duplicates(['delivery_start_utc','issue_at_utc','column'],keep='last');wide=d.pivot(index=['delivery_start_utc','issue_at_utc'],columns='column',values='value').reset_index();parts.append(wide);proof.append(d[['delivery_start_utc','issue_at_utc','available_at_utc','published_at_utc','model_init_utc']])
 new=pd.read_parquet(B/'output/trading_physical_2026/physical_inputs_2026.parquet');weathercols=[c for c in new if c.startswith(('temperature_','wind_speed_80m_','total_cloud_cover_forecast_pct_'))];assert pd.to_datetime(new.weather_available_at_utc,utc=True).le(new.issue_at_utc).all();parts.append(new[['delivery_start_utc','issue_at_utc']+weathercols]);wide=pd.concat(parts,ignore_index=True).groupby(['delivery_start_utc','issue_at_utc']).first().reset_index();w=f[['delivery_start_utc','issue_at_utc']].merge(wide,on=['delivery_start_utc','issue_at_utc'],how='left',validate='one_to_one').drop(columns=['delivery_start_utc','issue_at_utc']);allweather=list(w);w['weather_complete_flag']=w[allweather].notna().all(axis=1).astype(float)
 for c in list(w):
  if c.startswith('temperature_'):w[c+'_hdd']=np.maximum(18-w[c],0);w[c+'_cdd']=np.maximum(w[c]-18,0)
  if c.startswith('wind_speed_80m_'):w[c+'_square']=w[c]**2;w[c+'_cube']=w[c]**3
 for name,(lat,lon) in SITES.items():
  w['daylight_'+name]=daylight(f.delivery_start_utc,lat,lon);w['cloud_daylight_'+name]=w['daylight_'+name]*(1-w['total_cloud_cover_forecast_pct_'+name]/100)
 cal=pd.DataFrame(features(f,'fourier'),columns=['calendar_'+str(i) for i in range(20)]);base=pd.read_parquet(OUT/'physical_features.parquet');x=pd.concat([cal,w.drop(columns='weather_complete_flag')],axis=1);actual=pd.read_parquet(OUT/'actual_physical_history.parquet');audit=[];cf=pd.DataFrame(index=f.index);root=OUT/'weather_component_models';root.mkdir(exist_ok=True)
 for variable in ['load','wind','solar']:
  y=actual[variable+'_mw'].reindex(f.delivery_start_utc).to_numpy();anchor=base['own_seasonal_forecast_'+variable+'_mw'];cf['weather_forecast_'+variable+'_mw']=np.nan
  for year in range(2022,2027):
   te=f.delivery_date.dt.year.eq(year)&w.weather_complete_flag.eq(1);first=f.loc[f.delivery_date.dt.year.eq(year),'issue_at_utc'].min();ready=f.delivery_start_utc+pd.Timedelta(hours=1,days=45);tr=f.delivery_date.dt.year.lt(year)&ready.le(first)&w.weather_complete_flag.eq(1)&pd.Series(np.isfinite(y))&anchor.notna()
   if tr.sum()<500:continue
   path=root/f'{year}_{variable}.joblib'
   if path.exists():bundle=joblib.load(path);fit=bundle['model']
   else:
    fit=LGBMRegressor(objective='regression_l1',n_estimators=150,num_leaves=7,min_child_samples=72,learning_rate=.04,reg_lambda=20,n_jobs=1,random_state=17,verbosity=-1);fit.fit(x.loc[tr],y[tr]-anchor.loc[tr]);bundle=dict(model=fit,features=list(x),target=variable,kind='WeatherresidualcorrectiontoownseasonalMWforecast',last_training_delivery=str(f.loc[tr].delivery_start_utc.max()),labels_available=str(ready.loc[tr].max()),first_issue=str(first),year=year);joblib.dump(bundle,path)
   cf.loc[te,'weather_forecast_'+variable+'_mw']=np.maximum(0,anchor.loc[te]+fit.predict(x.loc[te]));audit.append(dict(year=year,target=variable,training_hours=int(tr.sum()),first_issue=str(first),latest_training_available=str(ready.loc[tr].max())))
 cf['weather_forecast_net_load_mw']=cf.weather_forecast_load_mw-cf.weather_forecast_wind_mw-cf.weather_forecast_solar_mw
 for variable in ['load','wind','solar','net_load']:
  col='weather_forecast_'+variable+'_mw';cf[col+'_ramp']=cf[col].groupby(f.delivery_date).diff().fillna(0.)
 cf['weather_components_available']=cf[['weather_forecast_'+v+'_mw' for v in ['load','wind','solar']]].notna().all(axis=1).astype(float)
 old=pd.read_parquet(B/'code/reports/market_regimes_extended/model_inputs.parquet');r=admissible_days(pd.concat([old.loc[old.delivery_date.dt.year.lt(2026)],new],ignore_index=True).sort_values('delivery_start_utc').reset_index(drop=True));r=r.set_index('delivery_start_utc');capacity=r.dispatchable_capacity_mw.reindex(f.delivery_start_utc).to_numpy();cf['planning_available_capacity_gw']=capacity/1000.;cf['planning_supply_buffer_gw']=capacity/1000.-cf.weather_forecast_net_load_mw/1000.;cf['planning_supply_buffer_fraction']=(capacity-cf.weather_forecast_load_mw)/capacity;cf['planning_buffer_below5gw']=np.maximum(5-cf.planning_supply_buffer_gw,0.)
 for c in r:
  if c.startswith(('forecast_coast_','forecast_east_','forecast_far_west_','forecast_north_','forecast_north_central_','forecast_southern_','forecast_south_central_','forecast_west_')):cf[c]=r[c].reindex(f.delivery_start_utc).to_numpy()
 basic=pd.read_parquet(OUT/'inputs_physical_seasonal_history.parquet');full=pd.concat([basic,w.add_prefix('archived_'),cf.add_prefix('rich_')],axis=1);full.to_parquet(OUT/f'inputs_{GROUP}.parquet',index=False);pd.concat(proof,ignore_index=True).to_parquet(OUT/'historical_weather_admission.parquet',index=False);(OUT/'weather_component_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 (OUT/'recent_rich_features.json').write_text(json.dumps(dict(group=GROUP,features=list(w.add_prefix('archived_'))+list(cf.add_prefix('rich_')),provider='OriginalarchivedNOAAHRRRforecastsfrom2021;ownphysicalforecastcorrectionsfrom2022;publishedplanning/regionalfeatureswhereavailable.Not ERCOTpublishedMWforecastvintages.',first_weather_year=2021,first_component_year=2022,first_trainable_price_test_year=2023,alias='2011–2022pricefitscannotlearn2021weatherbecausevalidationyearisheldout;predictionsaliasphysicalhistorymodel.',weather_complete_hours_by_year={int(y):int(z.weather_complete_flag.sum()) for y,z in w.groupby(f.delivery_date.dt.year)},physical_label_delay='45daydeclaredpublicationassumption, revisedarchivesnotcertifiedoriginalreceipt'),indent=2)+'\n');print('Preparedallavailable2021+forecastweatherinputs',flush=True)

if __name__=='__main__':prepare()
