import pandas as pd,numpy as np
from powerforecast.trading_physical_history import masks
from powerforecast.trading_physical_history_data import LAG,fuel_name


def price_days():
    days=pd.date_range('2010-12-01','2026-12-03')
    return pd.DataFrame({'delivery_date':days,'issue_at_utc':(days-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')})


def test_initial_and_later_folds_keep_labels_out_of_the_future():
    f=price_days();ready=(f.delivery_date+pd.Timedelta(days=1,hours=9)).dt.tz_localize('America/Chicago').dt.tz_convert('UTC')
    for year in [2011,2012,2013,2026]:
      for window in ['expanding','rolling_3y']:
        tr,va,te=masks(f,year,window)
        assert ready[tr].max()<=f.loc[va,'issue_at_utc'].min()
        assert ready[va].max()<=f.loc[te,'issue_at_utc'].min()
        assert not (tr&va).any() and not (tr&te).any()
    tr,va,te=masks(f,2011,'expanding');assert tr.sum()==15 and va.sum()==14


def test_expanding_retains_2010_warmup_rolling_has_exact_three_year_range():
    f=price_days();expanded,_,_=masks(f,2026,'expanding');rolling,_,_=masks(f,2026,'rolling_3y')
    assert f.loc[expanded,'delivery_date'].min()==pd.Timestamp('2010-12-01')
    assert f.loc[rolling,'delivery_date'].min()==pd.Timestamp('2022-01-01')
    assert f.loc[rolling,'delivery_date'].max()==pd.Timestamp('2024-12-30')


def test_delayed_generation_lag_is_available_at_every_delivery_hour():
    grid=pd.date_range('2026-11-01',periods=25,freq='h',tz='America/Chicago').tz_convert('UTC')
    delivery_day=grid.tz_convert('America/Chicago').tz_localize(None).normalize()
    issue=(delivery_day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    prior=grid-pd.Timedelta(days=49)
    assert ((prior+pd.Timedelta(hours=1)+LAG)<=issue).all()


def test_native_legacy_generation_names_map_to_correct_quantities():
    assert fuel_name('Wnd')=='wind_mw'
    assert fuel_name('Sun')=='solar_mw'
    assert fuel_name('Gas-CC')==fuel_name('Gas_GT')=='gas_mw'
    assert fuel_name('Coal')=='coal_mw'


def test_weekday_medians_do_not_peek_at_either_repeated_fallback_hour():
    from powerforecast.trading_physical_history import weekday_controls
    grid=pd.date_range('2026-10-01','2026-11-09',freq='h',inclusive='left',tz='America/Chicago').tz_convert('UTC')
    local=grid.tz_convert('America/Chicago');f=pd.DataFrame({'delivery_start_utc':grid,'delivery_date':local.tz_localize(None).normalize(),'hour_ending':local.hour+1,'rt_price_usd_mwh':np.arange(len(grid),dtype=float),'da_actual':20.})
    target=f.delivery_date.eq('2026-11-01');before=weekday_controls(f);changed=f.copy();changed.loc[target,'rt_price_usd_mwh']=1e9;after=weekday_controls(changed)
    assert (target&f.hour_ending.eq(2)).sum()==2
    for name in before:
      assert np.allclose(before[name]['rt'][target],after[name]['rt'][target])
      repeated=target&f.hour_ending.eq(2)
      assert np.unique(before[name]['rt'][repeated]).size==1
