import json,io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from .config import ROOT,DATA,PROCESSED

def normalize_context():
    raw=DATA/'raw'/'context'
    prices=[]
    for path in sorted(raw.glob('RTMLZHBSPP_*.zip')):
        with ZipFile(path) as z:
            for member in z.namelist():
                if not member.endswith('.xlsx'):
                    continue
                book=pd.ExcelFile(io.BytesIO(z.read(member)))
                for sheet in book.sheet_names:
                    data=pd.read_excel(book,sheet_name=sheet)
                    point='Settlement Point Name' if 'Settlement Point Name' in data else 'Settlement Point'
                    part=data[data[point].eq('HB_NORTH')].copy()
                    if part.empty:
                        raise ValueError('Missing North Hub RT data')
                    part['delivery_date']=pd.to_datetime(part['Delivery Date'],format='%m/%d/%Y')
                    if not part['Repeated Hour Flag'].isin(['N','Y']).all() or not part['Delivery Interval'].isin([1,2,3,4]).all():
                        raise ValueError('Invalid RT interval flags')
                    part['hour_ending']=pd.to_numeric(part['Delivery Hour'],errors='raise')
                    part['repeat']=part['Repeated Hour Flag'].eq('Y')
                    part['rt_price_usd_mwh']=pd.to_numeric(part['Settlement Point Price'],errors='raise')
                    if part.duplicated(['delivery_date','hour_ending','repeat','Delivery Interval']).any():
                        raise ValueError('Duplicate quarter-hour price')
                    grouped=part.groupby(['delivery_date','hour_ending','repeat']).rt_price_usd_mwh.agg(['mean','size'])
                    if not grouped['size'].eq(4).all():
                        raise ValueError('Incomplete four-quarter-hour RT coverage')
                    result=grouped.rename(columns={'mean':'rt_price_usd_mwh'}).drop(columns='size').reset_index()
                    result['source']=path.name+'::'+member+'::'+sheet
                    prices.append(result)
    rt=pd.concat(prices,ignore_index=True)
    if rt.duplicated(['delivery_date','hour_ending','repeat']).any() or not np.isfinite(rt.rt_price_usd_mwh).all():
        raise ValueError('Invalid hourly RT series')
    rt.to_parquet(PROCESSED/'north_hub_rt_hourly.parquet',index=False)
    weather=[]
    for path in sorted(raw.glob('noaa_dfw_*.csv')):
        data=pd.read_csv(path,usecols=['STATION','DATE','NAME','TMP'],dtype={'STATION':str,'TMP':str})
        temperature=data.TMP.str.split(',',expand=True)
        value=pd.to_numeric(temperature[0],errors='coerce')
        quality=temperature[1].isin(['0','1','4','5'])
        valid=quality & value.abs().lt(9000) & value.notna()
        selected=data[valid].copy()
        selected['temperature_c']=value[valid]/10
        selected['delivery_start_utc']=pd.to_datetime(selected.DATE,utc=True).dt.floor('h')
        hourly=selected.groupby('delivery_start_utc').agg(temperature_c=('temperature_c','mean'),observations=('temperature_c','size')).reset_index()
        hourly['source']=path.name
        weather.append(hourly)
    wx=pd.concat(weather,ignore_index=True)
    if wx.delivery_start_utc.duplicated().any():
        raise ValueError('Duplicate hourly weather output')
    wx.to_parquet(PROCESSED/'dfw_observed_weather.parquet',index=False)
    gas=pd.read_excel(raw/'henry_hub_daily.xls',sheet_name='Data 1',header=2)
    gas=gas.iloc[:,:2].copy()
    gas.columns=['date','henry_hub_usd_mmbtu']
    gas['date']=pd.to_datetime(gas.date,errors='raise')
    gas['henry_hub_usd_mmbtu']=pd.to_numeric(gas.henry_hub_usd_mmbtu,errors='raise')
    gas=gas[gas.date.between('2021-01-01','2025-12-31')]
    gas.to_parquet(PROCESSED/'henry_hub_daily.parquet',index=False)
    summary={'rt_hourly_rows':len(rt),'rt_start':str(rt.delivery_date.min()),'rt_end':str(rt.delivery_date.max()),
      'weather_hourly_rows':len(wx),'weather_start':str(wx.delivery_start_utc.min()),'weather_end':str(wx.delivery_start_utc.max()),
      'gas_rows':len(gas),'weather_note':'DFW point observations only, not a load-weighted ERCOT aggregate or forecast. ISD ceased updates in August2025; no gap filling.',
      'availability':'Observational datasets are EDA-only until original publication/version timestamps are audited.'}
    (ROOT/'reports'/'context_data_quality.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
    return summary
