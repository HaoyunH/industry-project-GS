"""After-event accounting/physical context for the equal-family average.

Realized grid values are diagnostic labels only, never order/sizing inputs.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import sys,json,hashlib
import numpy as np
import pandas as pd
from .config import DATA
from .hourly_price_challengers import hourly_index
from .rt15_data import normalize
from .trading_latest import complete_hourly

BASE=Path(__file__).resolve().parents[2]
OUT=BASE/'output/trading_diagnosis'


def eia_panel():
    frames=[]
    for p in (OUT/'raw').glob('EIA930_ERCO_*.csv'):
        f=pd.read_csv(p)
        time=pd.to_datetime(f['UTC Time at End of Hour'],format='mixed',utc=True)-pd.Timedelta(hours=1)
        d=pd.DataFrame({'delivery_start_utc':time,'eia_load_mw':pd.to_numeric(f['Demand (MW)'],errors='coerce')})
        for source,dest in [('Wind','wind'),('Solar','solar')]:
            cols=[c for c in f if c in [f'Net Generation (MW) from {source}',f'Net Generation (MW) from {source} without Integrated Battery Storage',f'Net Generation (MW) from {source} with Integrated Battery Storage']]
            d['eia_'+dest+'_mw']=f[cols].apply(pd.to_numeric,errors='coerce').sum(axis=1,min_count=1)
        for source,dest in [('Natural Gas','gas'),('Coal','coal'),('Nuclear','nuclear'),('Battery Storage','battery')]:
            c=f'Net Generation (MW) from {source}';d['eia_'+dest+'_mw']=pd.to_numeric(f[c],errors='coerce') if c in f else np.nan
        frames.append(d)
    return pd.concat(frames).sort_values('delivery_start_utc').drop_duplicates('delivery_start_utc',keep='last')


def native_load_2026():
    with ZipFile(OUT/'raw/Native_Load_2026.zip') as z:
        n,=[n for n in z.namelist() if n.endswith('.xlsx')]
        f=pd.read_excel(BytesIO(z.read(n)),engine='calamine')
    key=f['Hour Ending'].str.extract(r'^(\d+/\d+/\d+)\s+(\d+):')
    h=pd.DataFrame({'delivery_date':pd.to_datetime(key[0],format='%m/%d/%Y'),'hour_ending':key[1].astype(int),
                    'repeat':f['Hour Ending'].str.contains('DST',regex=False),'actual_load_mw':f.ERCOT})
    return pd.DataFrame({'delivery_start_utc':hourly_index(h),'actual_load_mw':h.actual_load_mw.to_numpy()})


def actual_panel():
    old=pd.read_parquet(OUT/'actual_2021_2025.parquet').rename(columns={'ercot_load_mw':'actual_load_mw','Wind':'actual_wind_mw','Solar':'actual_solar_mw'})
    old=old[['delivery_start_utc','actual_load_mw','actual_wind_mw','actual_solar_mw']]
    load=native_load_2026();parts=[]
    book=pd.ExcelFile(OUT/'raw/IntGenbyFuel2026.xlsx',engine='calamine')
    for sheet in ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']:
        f=pd.read_excel(book,sheet_name=sheet)
        if f.empty:continue
        fuel='Fuel' if 'Fuel' in f else 'Fuel Type'
        for _,r in f.loc[f[fuel].isin(['Wind','Solar'])].iterrows():
            for he in range(1,25):
                cols=[f'{i//4}:{15*(i%4):02d}' for i in range((he-1)*4+1,he*4+1)]
                values=pd.to_numeric(r.reindex(cols),errors='coerce')
                if values.isna().any():continue
                parts.append(dict(delivery_date=pd.Timestamp(r.Date),hour_ending=he,repeat=False,fuel=r[fuel],value=float(values.sum())))
    g=pd.DataFrame(parts).pivot_table(index=['delivery_date','hour_ending','repeat'],columns='fuel',values='value',aggfunc='last').reset_index()
    # Spring-forward absent hours are not emitted when all four values are missing.
    idx=hourly_index(g);g['delivery_start_utc']=idx
    new=load.merge(g[['delivery_start_utc','Wind','Solar']].rename(columns={'Wind':'actual_wind_mw','Solar':'actual_solar_mw'}),on='delivery_start_utc',how='outer')
    actual=pd.concat([old,new],ignore_index=True).merge(eia_panel(),on='delivery_start_utc',how='outer',validate='one_to_one')
    for kind in ['load','wind','solar']:
        c='actual_'+kind+'_mw';actual[c+'_source']=np.where(actual[c].notna(),'ERCOT annual actual','EIA-930 reported actual proxy')
        actual[c]=actual[c].fillna(actual['eia_'+kind+'_mw'])
    actual['actual_net_load_mw']=actual.actual_load_mw-actual.actual_wind_mw-actual.actual_solar_mw
    return actual


def multi_hub_panel():
    target=OUT/'all_hub_prices.parquet'
    if target.exists():return pd.read_parquet(target)
    paths=[DATA/'raw/context/RTMLZHBSPP_2025.zip',BASE/'output/trading_latest/raw/1304455757_RTMLZHBSPP_2026.zip']
    frames=[]
    for p in paths:
        with ZipFile(p) as z:
            n,=[n for n in z.namelist() if n.endswith('.xlsx')];book=pd.ExcelFile(BytesIO(z.read(n)),engine='calamine')
        for sheet in book.sheet_names:
            f=pd.read_excel(book,sheet_name=sheet)
            point='Settlement Point Name' if 'Settlement Point Name' in f else 'Settlement Point'
            for hub in ['HB_NORTH','HB_SOUTH','HB_HOUSTON','HB_WEST']:
                rows=f.loc[f[point].eq(hub),['Delivery Date','Delivery Hour','Delivery Interval','Repeated Hour Flag','Settlement Point Price']]
                if rows.empty:continue
                s=complete_hourly(normalize(rows.itertuples(index=False,name=None)).set_index('delivery_start_utc').price)
                frames.append(s.rename('rt_'+hub.lower()).rename_axis('delivery_start_utc').reset_index())
    long=pd.concat(frames,ignore_index=True)
    wide=long.groupby('delivery_start_utc').first().reset_index()
    wide['rt_other_hubs_mean']=wide[['rt_hb_south','rt_hb_houston','rt_hb_west']].mean(axis=1)
    wide['north_minus_other_hubs']=wide.rt_hb_north-wide.rt_other_hubs_mean
    wide.to_parquet(target,index=False);return wide


def run():
    runtime=BASE/'output/local_runtime'
    if str(runtime) not in sys.path:sys.path.insert(0,str(runtime))
    actual=actual_panel();actual.to_parquet(OUT/'actual_physical_context.parquet',index=False)
    original=pd.read_parquet(BASE/'code/reports/market_regimes_extended/model_inputs.parquet')
    new=pd.read_parquet(BASE/'output/trading_physical_2026/physical_inputs_2026.parquet')
    physical=pd.concat([original.loc[original.delivery_date.dt.year.eq(2025)],new],ignore_index=True)
    columns=['delivery_start_utc','forecast_load_mw','forecast_wind_mw','forecast_solar_mw','forecast_net_load_mw','supply_buffer_gw']
    o=pd.read_parquet(BASE/'output/trading_ensemble/family_mean_orders.parquet')
    o=o.merge(physical[columns],on='delivery_start_utc',validate='one_to_one').merge(actual,on='delivery_start_utc',how='left',validate='one_to_one')
    o=o.merge(multi_hub_panel(),on='delivery_start_utc',how='left',validate='one_to_one')
    o['volume']=o.sized_filled_mw.abs();o['gross']=o.sized_filled_mw*(o.rt_price_usd_mwh-o.da_actual)
    o['net_load_miss_gw']=(o.actual_net_load_mw-o.forecast_net_load_mw)/1000
    o['load_miss_gw']=(o.actual_load_mw-o.forecast_load_mw)/1000
    o['wind_shortfall_gw']=(o.forecast_wind_mw-o.actual_wind_mw)/1000
    o['solar_shortfall_gw']=(o.forecast_solar_mw-o.actual_solar_mw)/1000
    o['realized_price_forecast_error']=o.rt_price_usd_mwh-o.predicted_rt
    o['post_event_netload_underforecast_5gw']=o.net_load_miss_gw.gt(5)
    o['post_event_north_premium_50']=o.north_minus_other_hubs.gt(50)
    o.to_parquet(OUT/'average_event_hourly.parquet',index=False)
    d=o.groupby('delivery_date').agg(net=('sized_net_pnl','sum'),gross=('gross','sum'),volume=('volume','sum'))
    events=[]
    for year,g in d.groupby(d.index.year):
        days=g.nsmallest(8,'net').index.union(pd.to_datetime(['2026-01-25','2026-01-26']) if year==2026 else pd.DatetimeIndex([]))
        for day in days:
            h=o.loc[o.delivery_date.eq(day)&o.volume.gt(0)].copy()
            worst=h.nsmallest(1,'sized_net_pnl')
            if worst.empty:continue
            r=worst.iloc[0]
            events.append(dict(delivery_date=str(day.date()),daily_net=float(d.loc[day,'net']),worst_hour_ending=int(r.hour_ending),hour_net=float(r.sized_net_pnl),
              predicted_rt=float(r.predicted_rt),da=float(r.da_actual),actual_rt=float(r.rt_price_usd_mwh),
              forecast_load_gw=float(r.forecast_load_mw/1000),actual_load_gw=float(r.actual_load_mw/1000),
              forecast_wind_gw=float(r.forecast_wind_mw/1000),actual_wind_gw=float(r.actual_wind_mw/1000),
              forecast_solar_gw=float(r.forecast_solar_mw/1000),actual_solar_gw=float(r.actual_solar_mw/1000),
              net_load_miss_gw=float(r.net_load_miss_gw),north_minus_other_hubs=float(r.north_minus_other_hubs),
              gas_gw=float(r.eia_gas_mw/1000),battery_gw=float(r.eia_battery_mw/1000),
              load_actual_source=r.actual_load_mw_source))
    events=pd.DataFrame(events);events.to_csv(OUT/'average_loss_event_summary.csv',index=False)
    groups=[];totals=[]
    for year,f in o.groupby(o.delivery_date.dt.year):
        for scope,z in [('all',f),('excluding_jan25_26',f.loc[~f.delivery_date.isin(pd.to_datetime(['2026-01-25','2026-01-26']))])]:
            v=z.volume.sum();totals.append(dict(year=year,scope=scope,net=z.sized_net_pnl.sum(),gross=z.gross.sum(),volume=v,gross_per_mwh=z.gross.sum()/v,net_per_mwh=z.sized_net_pnl.sum()/v))
        for key in ['post_event_netload_underforecast_5gw','post_event_north_premium_50']:
            for label,z in f.loc[f.volume.gt(0)].groupby(key):
                groups.append(dict(year=year,diagnostic=key,present=bool(label),hours=len(z),net=z.sized_net_pnl.sum(),volume=z.volume.sum(),
                   gross_per_mwh=z.gross.sum()/z.volume.sum(),mean_netload_miss_gw=z.net_load_miss_gw.mean()))
    pd.DataFrame(totals).to_csv(OUT/'average_gross_cost_decomposition.csv',index=False)
    pd.DataFrame(groups).to_csv(OUT/'average_post_event_groups.csv',index=False)
    print(events.to_string(index=False),flush=True)
    print(pd.DataFrame(groups).to_string(index=False),flush=True)

if __name__=='__main__':run()
