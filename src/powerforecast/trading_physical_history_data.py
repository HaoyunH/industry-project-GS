"""Long historical actuals and conservative own physical forecasts.

NOT archived ERCOT forecasts and NOT historical weather forecasts. Actuals are
used only after an explicit45-day assumed publication lag. Current archives may
contain revisions; this is a final-archive delayed-physical replay.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
from datetime import time,datetime
import sys,re,json
import torch
import numpy as np,pandas as pd,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from .prospective import interval_map
from .load_clean import normalize_frame
from .benchmark import features
B=Path(__file__).resolve().parents[2];OUT=B/'output/trading_physical_history';sys.path.insert(0,str(B/'output/local_runtime'))
LAG=pd.Timedelta(days=45)


def load_year(path,year):
    payload=path
    if path.suffix=='.zip':
      with ZipFile(path) as z:
       n,=[n for n in z.namelist() if n.lower().endswith(('.xlsx','.xls'))];payload=BytesIO(z.read(n))
    f=pd.read_excel(payload,engine='calamine');grid=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',freq='h',inclusive='left',tz='America/Chicago').tz_convert('UTC')
    if 'Hour_End' in f:
      h=grid.tz_convert('America/Chicago');nominal=h.tz_localize(None)+pd.Timedelta(hours=1);elapsed=(h+pd.Timedelta(hours=1)).tz_localize(None);expected=nominal.where(nominal>=elapsed,elapsed)
      if len(f)!=len(grid) or not pd.DatetimeIndex(pd.to_datetime(f.Hour_End).dt.round('h')).equals(expected):raise ValueError('Legacy load hour mismatch '+str(year))
      ix=grid
    else:
      a=normalize_frame(f,str(path));day=pd.to_datetime(a.delivery_date);rep=a.hour_ending_label.str.contains('DST',case=False,regex=False);maps={d:interval_map(d) for d in day.unique()};ix=pd.DatetimeIndex([maps[d][(int(h),bool(r))] for d,h,r in zip(day,a.hour_ending,rep)])
      if not ix.equals(grid):raise ValueError('Modern load hour mismatch '+str(year))
    cols={c:'region_'+c.lower()+'_mw' for c in f if c not in ['Hour_End','HourEnding','Hour Ending','Hour Ending DST','ERCOT']}
    out=pd.DataFrame({'load_mw':pd.to_numeric(f.ERCOT).to_numpy()},index=ix)
    for c,name in cols.items():
      if pd.api.types.is_numeric_dtype(f[c]):out[name]=f[c].to_numpy()
    return out


def fuel_name(raw):
    s=str(raw).strip().lower().replace('-','_').replace(' ','_')
    if s in ['wnd','wind']:return 'wind_mw'
    if s in ['sun','solar']:return 'solar_mw'
    if s.startswith('gas') or s in ['natural_gas']:return 'gas_mw'
    if s in ['coal','coal_and_lignite']:return 'coal_mw'
    if s=='nuclear':return 'nuclear_mw'
    if s=='hydro':return 'hydro_mw'
    if s in ['power_storage','storage']:return 'storage_mw'
    return 'other_mw'


def fuel_year(payload,year):
    sheets=pd.read_excel(payload,sheet_name=None,engine='calamine');parts=[];skips=[];bad_sheets=[];bad_rows=[]
    for sheet,f in sheets.items():
      if not re.match(r'^(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)',str(sheet),re.I):continue
      if 'Fuel' in f and 'Date' in f:
       dates=pd.to_datetime(f.Date,errors='coerce');fuels=f.Fuel
      else:
       dc=next((c for c in f if re.sub('[^a-z]','',str(c).lower())=='datefuel'),None)
       if dc is None:continue
       z=f[dc].astype(str).str.extract(r'^(\d{1,2}/\d{1,2}/\d{2,4})\s*[-_]\s*(.+)$');dates=pd.to_datetime(z[0],format='mixed',errors='coerce');fuels=z[1]
      if pd.DataFrame({'day':dates,'fuel':fuels}).dropna().duplicated().any():raise ValueError(f'Duplicate fuel/date {year}/{sheet}')
      clock={};extra={}
      for c in f:
       if isinstance(c,pd.Timedelta):minutes=int(c.total_seconds()/60)%1440
       elif isinstance(c,(time,datetime)):minutes=c.hour*60+c.minute
       elif isinstance(c,(int,float)) and 0<=c<=1 and np.isclose(c*96,round(c*96)):minutes=int(round(c*1440))%1440
       else:
        mt=re.fullmatch(r'(\d{1,2}):(\d{2})(?::00)?(?:\s*\(DST\)|\.1)?',str(c))
        if not mt:continue
        minutes=int(mt[1])*60+int(mt[2])
       (extra if ('DST' in str(c) or str(c).endswith('.1')) else clock)[minutes]=c
      if len(clock)!=96:
       bad_sheets.append(dict(sheet=sheet,reason='Ambiguous or duplicate source quarter headers',recognized_quarters=len(clock)));continue
      total=next((c for c in ['Total','Daily MWH'] if c in f),None)
      for i in f.index[dates.notna()&fuels.notna()]:
       day=pd.Timestamp(dates.loc[i]).normalize();mp=interval_map(day);legacy=len(mp)!=24 and not extra
       if legacy:skips.append(str(day.date()));continue
       row=f.loc[i];vals=pd.to_numeric(row[list(clock.values())],errors='coerce')
       extvals=pd.to_numeric(row[list(extra.values())],errors='coerce') if extra else pd.Series(dtype=float)
       if total and pd.notna(row[total]) and not np.isclose(vals.sum()+extvals.sum(),float(row[total]),atol=max(.2,abs(float(row[total]))*1e-6)):
        bad_rows.append(dict(day=str(day.date()),fuel=fuel_name(fuels.loc[i]),reported_total=float(row[total]),quarter_sum=float(vals.sum()+extvals.sum())));continue
       target=fuel_name(fuels.loc[i])
       for he in range(1,25):
        keys=[clock[(15+60*(he-1))%1440],clock[(30+60*(he-1))%1440],clock[(45+60*(he-1))%1440],clock[(60*he)%1440]];v=pd.to_numeric(row[keys],errors='coerce').to_numpy(float)
        if np.isnan(v).all():continue
        if not np.isfinite(v).all():raise ValueError(f'Partial generation hour {year}/{day}/{he}')
        if (he,False) not in mp:continue
        parts.append((mp[(he,False)],target,float(v.sum())))
       if (2,True) in mp:
        keys=[extra.get(m) for m in [75,90,105,120]]
        if all(k is not None for k in keys):
         v=pd.to_numeric(row[keys],errors='coerce').to_numpy(float)
         if np.isfinite(v).all():parts.append((mp[(2,True)],target,float(v.sum())))
    if not parts:raise ValueError('No fuel values '+str(year))
    f=pd.DataFrame(parts,columns=['delivery_start_utc','fuel','mw']);out=f.groupby(['delivery_start_utc','fuel']).mw.sum().unstack('fuel').sort_index()
    for bad in bad_rows:
      if bad['fuel'] in out:out.loc[out.index.tz_convert('America/Chicago').tz_localize(None).normalize()==pd.Timestamp(bad['day']),bad['fuel']]=np.nan
    return out,dict(year=year,excluded_unreconciled_fuel_days=bad_rows,skipped_legacy_dst_days=sorted(set(skips)),excluded_ambiguous_sheets=bad_sheets,separately_reported_fuels=list(out),hours=len(out))


def actuals():
    OUT.mkdir(parents=True,exist_ok=True);norm=OUT/'normalized';norm.mkdir(exist_ok=True);fuel_audit=[];pieces=[]
    with ZipFile(B/'data/raw/fuelmix/FuelMixReport_PreviousYears.zip') as bundle:
      for year in range(2007,2026):
       p=norm/f'fuel_{year}.parquet';meta=norm/f'fuel_{year}.json'
       if not p.exists():
        payload=BytesIO(bundle.read(next(n for n in bundle.namelist() if str(year) in n))) if year<=2024 else B/'data/raw/fuelmix/IntGenbyFuel2025.xlsx';v,a=fuel_year(payload,year);v.to_parquet(p);meta.write_text(json.dumps(a,indent=2))
       fuel_audit.append(json.loads(meta.read_text()));pieces.append(pd.read_parquet(p));print('Normalized generation',year,flush=True)
    # 2026 native workbook covers Jan–Oct; no EIA values silently substitute.
    p2026=B/'output/trading_diagnosis/raw/IntGenbyFuel2026.xlsx'
    if p2026.exists():
      p=norm/'fuel_2026.parquet'
      if not p.exists():v,a=fuel_year(p2026,2026);v.to_parquet(p);fuel_audit.append(a)
      pieces.append(pd.read_parquet(p))
    fuel=pd.concat(pieces).sort_index();loads=[]
    for year in range(2007,2027):
      p=norm/f'load_{year}.parquet'
      if not p.exists():
       if year<=2020:source=next((OUT/'raw').glob(f'native_load_{year}.*'))
       else:source=B/f'data/raw/load_archive/ercot_native_load_{year}.zip'
       if year==2026 and (OUT/'raw/native_load_2026_latest.zip').exists():source=OUT/'raw/native_load_2026_latest.zip'
       if year==2026:
        # Partial modern-year files cannot pass the full-year grid validator.
        with ZipFile(source) as z:
         n,=[n for n in z.namelist() if n.lower().endswith(('.xlsx','.xls'))];raw=pd.read_excel(BytesIO(z.read(n)),engine='calamine');a=normalize_frame(raw,str(source));day=pd.to_datetime(a.delivery_date);rep=a.hour_ending_label.str.contains('DST',regex=False);maps={d:interval_map(d) for d in day.unique()};ix=pd.DatetimeIndex([maps[d][(int(h),bool(r))] for d,h,r in zip(day,a.hour_ending,rep)]);v=pd.DataFrame({'load_mw':a.ercot_load_mw.to_numpy()},index=ix)
        for c in raw:
         if c!='ERCOT' and pd.api.types.is_numeric_dtype(raw[c]):v['region_'+c.lower()+'_mw']=raw[c].to_numpy()
       else:v=load_year(source,year)
       v.to_parquet(p)
      v=pd.read_parquet(p)
      aliases={'region_fwest_mw':'region_far_west_mw','region_north_c_mw':'region_north_central_mw','region_ncent_mw':'region_north_central_mw','region_south_mw':'region_southern_mw','region_south_c_mw':'region_south_central_mw','region_scent_mw':'region_south_central_mw'}
      v=v.rename(columns=aliases);loads.append(v);print('Normalized load',year,flush=True)
    out=pd.concat(loads).sort_index().join(fuel,how='outer');out.index.name='delivery_start_utc'
    if not out.index.is_unique:raise ValueError('Duplicate physical timestamps')
    out.to_parquet(OUT/'actual_physical_history.parquet');(OUT/'fuel_schema_audit.json').write_text(json.dumps(fuel_audit,indent=2)+'\n')
    coverage=[]
    for y,g in out.groupby(out.index.tz_convert('America/Chicago').year):
      coverage.append(dict(year=int(y),**{c:int(g[c].notna().sum()) for c in out}))
    pd.DataFrame(coverage).to_csv(OUT/'actual_physical_coverage.csv',index=False);return out


def build():
    target=OUT/'actual_physical_history.parquet';a=pd.read_parquet(target) if target.exists() else actuals()
    # Price support starts at nodal December2010. Include it in later training.
    p=pd.read_parquet(B/'output/trading_walkforward/price_panel.parquet')
    rt=pd.read_parquet(B/'output/trading_history/rt_2010_hourly.parquet').set_index('delivery_start_utc').price
    da=pd.read_parquet(B/'output/trading_history/da_2010_hourly.parquet').set_index('delivery_start_utc').price
    early=pd.concat([rt.rename('rt_price_usd_mwh'),da.rename('da_actual')],axis=1).rename_axis('delivery_start_utc').reset_index();local=early.delivery_start_utc.dt.tz_convert('America/Chicago');early['delivery_date']=local.dt.tz_localize(None).dt.normalize();early['hour_ending']=local.dt.hour+1;early['issue_at_utc']=pd.DatetimeIndex(early.delivery_date-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC');f=pd.concat([early,p.drop(columns='labels_available_at_utc')],ignore_index=True).sort_values('delivery_start_utc').reset_index(drop=True)
    f.to_parquet(OUT/'price_panel.parquet',index=False)
    physical=pd.DataFrame(index=f.index);audit=[];folds=OUT/'component_models';folds.mkdir(exist_ok=True)
    af=pd.DataFrame({'delivery_date':a.index.tz_convert('America/Chicago').tz_localize(None).normalize(),'hour_ending':a.index.tz_convert('America/Chicago').hour+1},index=a.index)
    ax=pd.DataFrame(features(af,'fourier'),index=a.index,columns=['calendar_'+str(i) for i in range(20)]);ax['trend_years']=(a.index-pd.Timestamp('2007-01-01',tz='UTC')).total_seconds()/(365.2425*86400)
    fx=pd.DataFrame(features(f,'fourier'),index=f.index,columns=['calendar_'+str(i) for i in range(20)]);fx['trend_years']=(f.delivery_start_utc-pd.Timestamp('2007-01-01',tz='UTC')).dt.total_seconds()/(365.2425*86400)
    for variable in ['load_mw','wind_mw','solar_mw']:
      pred=np.full(len(f),np.nan)
      for month,ix in f.groupby(f.delivery_date.dt.to_period('M')).groups.items():
       ids=np.asarray(ix);issue=f.loc[ids,'issue_at_utc'].min();eligible=(a.index+pd.Timedelta(hours=1)+LAG<=issue)&(a.index>=issue-pd.DateOffset(years=3))&a[variable].notna().to_numpy()
       if eligible.sum()<168:continue
       path=folds/f'{month}_{variable}.joblib'
       if path.exists():saved=joblib.load(path);model=saved['model']
       else:
        model=make_pipeline(StandardScaler(),Ridge(alpha=100.));model.fit(ax.loc[eligible],a.loc[eligible,variable]);joblib.dump(dict(model=model,features=list(ax),last_training_hour=str(a.index[eligible].max()),max_training_available=str((a.index[eligible]+pd.Timedelta(hours=1)+LAG).max()),issue=str(issue),target=variable),path)
       values=np.maximum(0,model.predict(fx.loc[ids]));pred[ids]=values;audit.append(dict(month=str(month),variable=variable,training_hours=int(eligible.sum()),max_available=str((a.index[eligible]+pd.Timedelta(hours=1)+LAG).max()),first_issue=str(issue)))
      physical['own_seasonal_forecast_'+variable]=pred;physical[variable+'_forecast_unavailable']=np.isnan(pred).astype(float)
      print('Built own seasonal forecasts',variable,flush=True)
    physical['forecast_residual_after_reported_renewables_mw']=physical.own_seasonal_forecast_load_mw-physical.own_seasonal_forecast_wind_mw-physical.own_seasonal_forecast_solar_mw.fillna(0.)
    physical['solar_unreported_flag']=physical.solar_mw_forecast_unavailable
    # Delayed actuals complement the independent calendar-driven MW forecasts.
    times=pd.DatetimeIndex(f.delivery_start_utc)-pd.Timedelta(days=49)
    if not ((times+pd.Timedelta(hours=1)+LAG)<=pd.DatetimeIndex(f.issue_at_utc)).all():raise ValueError('Physical lag would see future')
    for c in a:
      physical['historical_49d_'+c]=a[c].reindex(times).to_numpy()
    physical.to_parquet(OUT/'physical_features.parquet',index=False);(OUT/'component_fold_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    (OUT/'data_contract.json').write_text(json.dumps(dict(start='December1,2010 comparable nodal prices;2007onwardphysicalactuals for warmup',physical='Own monthly-refitted seasonal Ridge MW forecasts from past3years, trained only on labels aged45days.49daylaggedphysicalactualfeatures. No realized future values. Not archived ERCOT or weather forecasts.',delay='45dayhistoricalphysicalpublication lag is an explicit monthly-report assumption. Current annual archives include later revisions; no fully certified original receipt tape.',solar='Not separately reported before2011. Missing values stay missing with flags. Residual demand excludes unreported solar only with explicit flag; no claim solar equals zero.',missing='Legacy DSTfuel days excluded if repeat-hour mapping ambiguous. No EIA substitution. Recentmissingload/generation becomes inputmissingness, not future-fill.',models='Price models must train and validate chronologically.2010isinitialwarmup; no fabricated full2010annualtest.'),indent=2)+'\n')

if __name__=='__main__':build()
