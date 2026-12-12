"""Normalize prospective snapshots; raw publication and capture times retained."""
import io,json
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
from .config import DATA,PROCESSED,ROOT

def interval_map(day):
    date=pd.Timestamp(day).normalize()
    start=date.tz_localize('America/Chicago').tz_convert('UTC')
    end=(date+pd.Timedelta(days=1)).tz_localize('America/Chicago').tz_convert('UTC')
    grid=pd.date_range(start,end,freq='h',inclusive='left')
    he=grid.tz_convert('America/Chicago').hour+1
    repeat=pd.Series(he).duplicated().to_numpy()
    return {(int(h),bool(r)):t for h,r,t in zip(he,repeat,grid)}

def normalize_public_vintages():
    manifests=sorted((DATA/'raw'/'public_forecasts').glob('manifest_*.json'))
    rows=[]
    for path in manifests:
        for record in json.loads(path.read_text()):
            with ZipFile(record['file']) as z:
                members=[n for n in z.namelist() if n.endswith('.csv')]
                if not members:
                    continue  # XML duplicate exports remain untouched in raw storage.
                member=members[0]
                data=pd.read_csv(io.BytesIO(z.read(member)))
            product=record['product']
            if product=='NP3-565-CD':
                data=data[data.InUseFlag.eq('Y')].copy()
                datecol,hourcol,valuecol,feature='DeliveryDate','HourEnding','SystemTotal','load_forecast_mw'
            elif product=='NP4-732-CD':
                datecol,hourcol,valuecol,feature='DELIVERY_DATE','HOUR_ENDING','STWPF_SYSTEM_WIDE','wind_forecast_mw'
            else:
                datecol,hourcol,valuecol,feature='DELIVERY_DATE','HOUR_ENDING','STPPF_SYSTEM_WIDE','solar_forecast_mw'
            published=pd.Timestamp(record['published_at_source']).tz_convert('UTC')
            retrieved=pd.Timestamp(record['retrieved_at_utc']).tz_convert('UTC')
            available=max(published,retrieved)
            dates=pd.to_datetime(data[datecol],format='%m/%d/%Y')
            hours=pd.to_numeric(data[hourcol].astype(str).str.extract(r'^(\d{1,2})(?::00)?$',expand=False),errors='raise')
            if hours.isna().any() or not hours.between(1,24).all() or not data.DSTFlag.isin(['Y','N']).all():
                raise ValueError('Unrecognized forecast hour/DST flags')
            repeat=data.DSTFlag.eq('Y')
            if pd.DataFrame({'day':dates,'he':hours,'repeat':repeat}).duplicated().any():
                raise ValueError('More than one in-use forecast model per delivery interval')
            cache={}
            for i in data.index:
                date=dates.loc[i]
                if date not in cache:
                    cache[date]=interval_map(date)
                key=(int(hours.loc[i]),bool(repeat.loc[i]))
                if key not in cache[date]:
                    raise ValueError('Forecast interval not in physical UTC grid')
                delivery=cache[date][key]
                if delivery<=published:
                    continue
                value=float(data.loc[i,valuecol])
                if not np.isfinite(value):
                    raise ValueError('Nonfinite published forecast')
                rows.append({'delivery_start_utc':delivery,'published_at_utc':published,'available_at_utc':available,
                   'retrieved_at_utc':retrieved,'feature':feature,'location':'ERCOT','value':value,'kind':'forecast',
                   'source':record['url'],'version':record['doc_id'],'source_field':valuecol})
    result=pd.DataFrame(rows)
    if result.empty:
        raise ValueError('No future forecast rows')
    result=result.drop_duplicates(['delivery_start_utc','feature','published_at_utc','version'],keep='first')
    target=DATA/'feature_store'
    target.mkdir(exist_ok=True)
    result.to_parquet(target/'prospective_forecast_vintages.parquet',index=False)
    result.to_csv(ROOT/'reports'/'prospective_forecast_inventory.csv',index=False)
    summary={'rows':len(result),'features':result.feature.value_counts().to_dict(),
        'first_delivery_utc':str(result.delivery_start_utc.min()),'last_delivery_utc':str(result.delivery_start_utc.max()),
        'status':'Prospective captured data only; not 2021–2025 historical experiment coverage',
        'availability':'available_at is max(publication time, actual capture time), conservatively preventing retrospective capture leakage',
        'renewable_semantics':'STWPF/STPPF predict generation potential/HSL, not curtailment-adjusted actual output. Forecast net load is a proxy.'}
    (ROOT/'reports'/'prospective_forecast_quality.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return result
