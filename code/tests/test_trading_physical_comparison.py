import numpy as np
import pandas as pd
from powerforecast.trading_physical_comparison import admissible_days
from powerforecast.trading_ercot_input_check import align_forecasts,replace_inputs


def day_frame(day='2025-01-02'):
    local=pd.Timestamp(day).tz_localize('America/Chicago');grid=pd.date_range(local,local+pd.Timedelta(days=1),freq='h',inclusive='left').tz_convert('UTC')
    issue=(local-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_convert('UTC')
    f=pd.DataFrame({'delivery_date':pd.Timestamp(day),'delivery_start_utc':grid,'issue_at_utc':issue})
    for c in ['component_labels_available_at_utc','region_available_at_utc','load_labels_available_at_utc','capacity_available_at_utc']:f[c]=issue-pd.Timedelta(hours=1)
    return f


def test_late_physical_feature_removes_whole_day_not_just_bad_hour():
    f=day_frame();f.loc[15,'capacity_available_at_utc']=f.issue_at_utc.iloc[0]+pd.Timedelta(seconds=1)
    assert admissible_days(f).empty
    assert len(admissible_days(day_frame()))==24


def test_native_forecast_alignment_rejects_post_cutoff_and_stale_versions():
    f=day_frame().iloc[:2];issue=f.issue_at_utc.iloc[0]
    r=pd.DataFrame({'delivery_hour':[f.delivery_start_utc.iloc[0]]*2+[f.delivery_start_utc.iloc[1]],'available_at_utc':[issue-pd.Timedelta(minutes=10),issue+pd.Timedelta(seconds=1),issue-pd.Timedelta(hours=4)],'value':[45000.,999999.,35000.]})
    x=align_forecasts(f,r)
    assert x.value.iloc[0]==45000.
    assert pd.isna(x.value.iloc[1])


def test_replacing_published_load_recomputes_netload_and_headroom():
    f=pd.DataFrame({'forecast_load_mw':[50000.],'forecast_wind_mw':[12000.],'forecast_solar_mw':[8000.],'forecast_net_load_mw':[30000.],'dispatchable_capacity_gw':[40.],'dispatchable_capacity_mw':[40000.]})
    o=pd.DataFrame({'ercot_load_mw':[60000.],'ercot_wind_mw':[10000.],'ercot_solar_mw':[5000.]})
    a=replace_inputs(f,o,'ercot_load');b=replace_inputs(f,o,'ercot_load_wind_solar')
    assert a.forecast_net_load_mw.iloc[0]==40000.
    assert a.supply_buffer_gw.iloc[0]==0.
    assert b.forecast_net_load_mw.iloc[0]==45000.
    assert b.supply_buffer_gw.iloc[0]==-5.
    assert b.buffer_below_5_gw.iloc[0]==10.
    assert f.forecast_load_mw.iloc[0]==50000.
