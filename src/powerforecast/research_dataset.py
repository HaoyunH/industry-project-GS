"""Original historical dataset generation; no plotting or extra models."""
import io,json
from zipfile import ZipFile
from pathlib import Path
import numpy as np
import pandas as pd
from .config import ROOT,DATA,PROCESSED
from .benchmark import canonical_load
from .load_clean import normalize_frame

def build_research_dataset():
    (ROOT / "docs").mkdir(parents=True, exist_ok=True)
    load=canonical_load()
    price=pd.read_parquet(PROCESSED/'north_hub_prices.parquet')
    rt=pd.read_parquet(PROCESSED/'north_hub_rt_hourly.parquet').rename(columns={'source':'rt_source'})
    fuel=pd.read_parquet(PROCESSED/'fuelmix_hourly.parquet')
    fuel=fuel.pivot(index=['delivery_date','hour_ending','repeat'],columns='fuel',values='generation_mw').reset_index()
    fuel.delivery_date=pd.to_datetime(fuel.delivery_date)
    key=['delivery_date','hour_ending','repeat']
    joined=load.merge(price,on=key,validate='one_to_one').merge(rt,on=key,validate='one_to_one').merge(fuel,on=key,validate='one_to_one')
    if len(joined)!=43824 or joined[['price_usd_mwh','rt_price_usd_mwh','Wind','Solar']].isna().any().any():
        raise ValueError('Research dataset coverage mismatch')
    joined=joined.rename(columns={'ercot_load_mw':'actual_load_mw','price_usd_mwh':'target_da_price_usd_mwh',
                                 'Wind':'actual_wind_mw','Solar':'actual_solar_mw','rt_price_usd_mwh':'actual_rt_price_usd_mwh'})
    joined['actual_net_load_mw']=joined.actual_load_mw-joined.actual_wind_mw-joined.actual_solar_mw
    wx=pd.read_parquet(PROCESSED/'dfw_observed_weather.parquet').rename(columns={'temperature_c':'observed_dfw_temperature_c','source':'weather_source'})
    joined=joined.merge(wx,on='delivery_start_utc',how='left',validate='one_to_one')
    gas=pd.read_parquet(PROCESSED/'henry_hub_daily.parquet').rename(columns={'date':'delivery_date','henry_hub_usd_mmbtu':'observed_henry_hub_usd_mmbtu'})
    joined=joined.merge(gas,on='delivery_date',how='left',validate='many_to_one').drop(columns='target')
    joined['point_in_time_certified']=False
    joined.to_parquet(PROCESSED/'ercot_hourly_research.parquet',index=False)
    dictionary={}
    for col in joined:
        role='audit_or_calendar'
        unit=None
        if col=='target_da_price_usd_mwh':
            role,unit='primary_price_target','USD/MWh'
        elif col.startswith('actual_') or col.startswith('observed_'):
            role='ex_post_observation_eda_only'
            unit='MW' if col.endswith('_mw') else ('USD/MWh' if col.endswith('usd_mwh') else ('degC' if col.endswith('_c') else 'USD/MMBtu'))
        dictionary[col]={'dtype':str(joined[col].dtype),'role':role,'unit':unit}
    meta={'rows':len(joined),'start':str(joined.delivery_date.min()),'end':str(joined.delivery_date.max()),
          'join_keys':key,'null_counts':{c:int(v) for c,v in joined.isna().sum().items() if v},
          'dictionary':dictionary,'availability':'Final archives, observations and forecast vintages are separate. No observed same-delivery fields can enter a pre-delivery model.',
          'rt_aggregation':'Arithmetic mean of four quarter-hour SPPs; all four required, not generation-weighted.',
          'fuel_units':'Quarter-hour fuel energy MWh summed across four intervals equals hourly average MW; daily totals reconciled to source workbook.',
          'gas':'Business-day spot observations; weekends/holidays remain null, no invented quote availability.',
          'weather':'One DFW station; no interpolation or load-weighted regional claim.'}
    (ROOT/'docs'/'RESEARCH_DATA_DICTIONARY.json').write_text(json.dumps(meta,indent=2))
    (ROOT/'reports'/'research_data_quality.json').write_text(json.dumps({k:v for k,v in meta.items() if k!='dictionary'},indent=2))
    # Preserve weather-zone values from original native-load workbooks.
    regions=[]
    zone_cols=['COAST','EAST','FWEST','NORTH','NCENT','SOUTH','SCENT','WEST']
    for path in sorted((DATA/'raw'/'load_archive').glob('*.zip')):
        with ZipFile(path) as z:
            for member in z.namelist():
                if not member.endswith('.xlsx'):
                    continue
                book=pd.ExcelFile(io.BytesIO(z.read(member)))
                for sheet in book.sheet_names:
                    d=pd.read_excel(book,sheet_name=sheet)
                    if not set(zone_cols+['ERCOT']).issubset(d.columns):
                        raise ValueError('Regional load columns missing')
                    normalized=normalize_frame(d,path.name+'::'+member+'::'+sheet)
                    if len(normalized)!=len(d):
                        raise ValueError('Regional alignment would drop rows')
                    zones=d[zone_cols].apply(pd.to_numeric,errors='raise').reset_index(drop=True)
                    zones['zone_sum_delta_mw']=zones.sum(axis=1)-normalized.ercot_load_mw.to_numpy()
                    zones['zone_sum_matches_system']=np.isclose(zones['zone_sum_delta_mw'],0,atol=.1)
                    regions.append(pd.concat([normalized.reset_index(drop=True),zones],axis=1))
    regional=pd.concat(regions,ignore_index=True)
    regional.to_parquet(PROCESSED/'weather_zone_actual_load.parquet',index=False)
    flagged=regional[~regional.zone_sum_matches_system]
    flagged.to_csv(ROOT/'reports'/'regional_source_discrepancies.csv',index=False)
    joined=joined.merge(regional[['source','hour_ending_label','zone_sum_delta_mw','zone_sum_matches_system']],on=['source','hour_ending_label'],validate='one_to_one')
    joined.to_parquet(PROCESSED/'ercot_hourly_research.parquet',index=False)
    meta['regional_discrepancy_rows']=len(flagged)
    meta['regional_discrepancy_max_mw']=float(flagged.zone_sum_delta_mw.abs().max()) if len(flagged) else 0
    meta['dictionary']['zone_sum_delta_mw']={'dtype':'float64','role':'source_quality_flag','unit':'MW'}
    meta['dictionary']['zone_sum_matches_system']={'dtype':'bool','role':'source_quality_flag','unit':None}
    meta['regional_handling']='Preserve source system total and all regional values. Exclude flagged rows only from regional profile averages; no silent correction.'
    (ROOT/'docs'/'RESEARCH_DATA_DICTIONARY.json').write_text(json.dumps(meta,indent=2))
    (ROOT/'reports'/'research_data_quality.json').write_text(json.dumps({k:v for k,v in meta.items() if k!='dictionary'},indent=2))
    return joined,regional

