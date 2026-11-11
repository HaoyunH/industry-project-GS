"""Explicit adapter for ERCOT hourly forecasts; never substitute actual GEN.

The renewable forecast targets HSL (uncurtailed potential), not realized output.
Samples captured today cannot certify an old forecast vintage.
"""
import io
from zipfile import ZipFile
import numpy as np
import pandas as pd

SPECS={
    'NP4-732-CD':('DELIVERY_DATE','HOUR_ENDING','STWPF_SYSTEM_WIDE','wind_forecast_mw','uncurtailed_power_potential_mw'),
    'NP4-737-CD':('DELIVERY_DATE','HOUR_ENDING','STPPF_SYSTEM_WIDE','solar_forecast_mw','uncurtailed_power_potential_mw'),
    'NP3-565-CD':('DeliveryDate','HourEnding','SystemTotal','load_forecast_mw','system_demand_mw'),
}

def aware(value):
    t=pd.Timestamp(value)
    if t.tzinfo is None:raise ValueError('Explicit timestamp offset required')
    return t.tz_convert('UTC')

def normalize_frame(frame,product,published_at,retrieved_at,version,source):
    """Current-capture availability is conservatively max(publication,retrieval).

    Load: choose exactly the InUseFlag=Y model. Renewables: explicitly choose
    the short-term forecast columns; alternative forecast types are not pooled.
    DSTFlag=Y denotes the second occurrence of a repeated local delivery hour.
    """
    if product not in SPECS:raise ValueError('Unknown product')
    datecol,hourcol,valuecol,feature,quantity=SPECS[product]
    required={datecol,hourcol,valuecol,'DSTFlag'}|({'InUseFlag','Model'} if product=='NP3-565-CD' else set())
    if not required.issubset(frame):raise ValueError('Missing forecast fields')
    f=frame.copy()
    if product=='NP3-565-CD':
        if not f.InUseFlag.isin(['Y','N']).all():raise ValueError('Unknown in-use flag')
        f=f[f.InUseFlag.eq('Y')].copy()
    if f.empty or not f.DSTFlag.isin(['Y','N']).all():raise ValueError('Empty data or unknown DST flag')
    dates=pd.to_datetime(f[datecol],format='%m/%d/%Y',errors='raise')
    text=f[hourcol].astype(str)
    hours=pd.to_numeric(text.str.extract(r'^(\d{1,2})(?::00)?$',expand=False),errors='raise')
    if hours.isna().any() or not hours.between(1,24).all():raise ValueError('Invalid hour-ending label')
    keys=list(zip(dates,hours.astype(int),f.DSTFlag.eq('Y')))
    if len(keys)!=len(set(keys)):raise ValueError('Ambiguous model/hour selection')
    times={}
    for day in dates.unique():
        day=pd.Timestamp(day);start=day.tz_localize('America/Chicago');end=(day+pd.Timedelta(days=1)).tz_localize('America/Chicago')
        grid=pd.date_range(start,end,freq='h',inclusive='left').tz_convert('UTC')
        local=grid.tz_convert('America/Chicago');seen=set()
        for t,h in zip(grid,local.hour+1):
            repeat=int(h) in seen;times[(day,int(h),repeat)]=t;seen.add(int(h))
    if any(k not in times for k in keys):raise ValueError('Nonexistent local delivery hour')
    values=pd.to_numeric(f[valuecol],errors='raise').to_numpy()
    if not np.isfinite(values).all() or (values<0).any():raise ValueError('Invalid forecast MW')
    published,retrieved=aware(published_at),aware(retrieved_at)
    if not version or not source:raise ValueError('Missing source/version')
    return pd.DataFrame({'delivery_start_utc':[times[k] for k in keys],
        'published_at_utc':published,'available_at_utc':max(published,retrieved),
        'retrieved_at_utc':retrieved,'feature':feature,'location':'ERCOT',
        'value':values,'kind':'forecast','source':source,'version':version,
        'product':product,'source_field':valuecol,'quantity_definition':quantity,
        'forecast_provider':'ERCOT','forecast_model':f.Model.to_numpy() if product=='NP3-565-CD' else valuecol,
        'historical_vintage_certified':False})

def normalize_zip(path,record):
    with ZipFile(path) as z:
        members=[n for n in z.namelist() if n.lower().endswith('.csv')]
        if len(members)!=1:raise ValueError('Expected one CSV per report ZIP')
        frame=pd.read_csv(io.BytesIO(z.read(members[0])))
    return normalize_frame(frame,record['product'],record['published_at'],record['retrieved_at_utc'],record['sha256'],record['url'])
