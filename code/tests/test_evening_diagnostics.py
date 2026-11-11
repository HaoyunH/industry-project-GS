import numpy as np
import pandas as pd
from powerforecast.evening_diagnostics import add_ramps,actual_power_frame


def test_ramps_never_bridge_forecast_issues_or_missing_hours():
    f=pd.DataFrame({'delivery_start_utc':pd.to_datetime(['2025-01-01T01:00Z','2025-01-01T02:00Z',
        '2025-01-01T04:00Z','2025-01-02T01:00Z']),
        'issue_at_utc':pd.to_datetime(['2024-12-31T15:00Z']*3+['2025-01-01T15:00Z']),
        'forecast_net_load_mw':[10000.,13000.,17000.,99000.],
        'forecast_solar_mw':[6000.,3000.,0.,0.]})
    a=add_ramps(f)
    assert a.net_ramp_1h_gw.iloc[1]==3
    assert a.solar_drop_1h_gw.iloc[1]==3
    assert a.net_ramp_1h_gw.iloc[[0,2,3]].isna().all()
    assert a.net_ramp_3h_gw.isna().all()


def test_ramps_use_native_utc_hours_across_fall_dst():
    t=pd.date_range('2025-11-02T05:00Z',periods=4,freq='h')
    f=pd.DataFrame({'delivery_start_utc':t,'issue_at_utc':pd.Timestamp('2025-11-01T14:00Z'),
        'forecast_net_load_mw':[10000.,11000.,12000.,13000.],
        'forecast_solar_mw':[0.,0.,0.,0.]})
    a=add_ramps(f)
    assert a.net_ramp_1h_gw.iloc[1:].eq(1).all()
    assert a.net_ramp_3h_gw.iloc[-1]==3


def test_posthoc_substitution_recomputes_derived_inputs_without_mutating_source():
    f=pd.DataFrame({'forecast_load_mw':[60000.],'forecast_wind_mw':[10000.],
       'forecast_solar_mw':[5000.],'forecast_net_load_mw':[45000.],
       'actual_load_mw':[65000.],'actual_wind_mw':[8000.],'actual_solar_mw':[2000.],
       'dispatchable_capacity_mw':[58000.],'capacity_source':['published.xlsx']})
    before=f.copy(deep=True);a=actual_power_frame(f,['load','wind','solar'])
    pd.testing.assert_frame_equal(f,before)
    assert a.forecast_net_load_mw.iloc[0]==55000
    assert a.supply_buffer_gw.iloc[0]==3
    assert a.buffer_below_5_gw.iloc[0]==2
    assert np.isclose(a.supply_buffer_fraction.iloc[0],3000/68000)
    assert a.capacity_source.iloc[0]=='published.xlsx'
