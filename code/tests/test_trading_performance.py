import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_performance import daily_sharpe,capital_statistics
from powerforecast.trading_physical_2026 import model_eligibility,validate_weather
from powerforecast.hrrr import prefix_for,historical_availability


def test_sharpe_includes_idle_days_and_is_invariant_to_constant_capital_scale():
    d=pd.DataFrame({'delivery_date':pd.date_range('2026-01-01',periods=5),'net_pnl':[10.,0.,-5.,0.,5.]})
    expected=np.sqrt(365)*d.net_pnl.mean()/d.net_pnl.std(ddof=1)
    assert daily_sharpe(d)['sharpe_active_daily_annualized']==pytest.approx(expected)
    assert daily_sharpe(d,capital=1000)['sharpe_active_daily_annualized']==pytest.approx(expected)
    assert daily_sharpe(d)['sharpe_days']==5


def test_no_trade_sharpe_is_undefined_not_a_positive_strategy():
    d=pd.DataFrame({'delivery_date':pd.date_range('2026-01-01',periods=5),'net_pnl':0.})
    assert np.isnan(daily_sharpe(d)['sharpe_active_daily_annualized'])
    with pytest.raises(ValueError):daily_sharpe(pd.concat([d,d.iloc[:1]]))


def test_capital_notional_does_not_become_initial_capital():
    orders=pd.DataFrame({'sized_filled_mw':[-1.,0.],'da_actual':[50.,100.],'rt_price_usd_mwh':[30.,200.]})
    daily=pd.DataFrame({'previous_reserved_stress':[0.,100.],'submitted_stress':[100.,200.]})
    r=capital_statistics(orders,daily)
    assert r['initial_account_capital']==5_000_000
    assert r['absolute_da_leg_notional']==50 and r['absolute_rt_leg_notional']==30
    assert r['two_leg_absolute_turnover']==80 and r['peak_combined_reserved_stress']==300


def test_january_cannot_use_annual_labels_released_in_february():
    versions={2025:'2025-01-11T16:32Z',2026:'2026-02-05T22:35Z'}
    assert model_eligibility(pd.Timestamp('2026-01-24T15:00Z'),versions)==2025
    assert model_eligibility(pd.Timestamp('2026-02-06T15:00Z'),versions)==2026


def test_fallback_cycle_must_still_be_available_before_issue():
    cycle,prefix=prefix_for('2026-02-22',cycle_hour=12)
    assert '_12z_' in prefix
    assert historical_availability([{'last_modified_utc':'2026-02-21T14:00Z'}],cycle,pd.Timestamp('2026-02-21T15:00Z'))<=pd.Timestamp('2026-02-21T15:00Z')
    with pytest.raises(ValueError):historical_availability([{'last_modified_utc':'2026-09-30T13:30Z'}],pd.Timestamp('2026-09-30T12:00Z'),pd.Timestamp('2026-09-30T14:00Z'))


def test_weather_frame_rejects_a_post_cutoff_value():
    f=pd.DataFrame({'value':[20.],'available_at_utc':['2026-01-24T15:01Z'],'published_at_utc':['2026-01-24T14:00Z'],
                    'model_init_utc':['2026-01-24T06:00Z'],'issue_at_utc':['2026-01-24T15:00Z']})
    with pytest.raises(ValueError,match='Post-cutoff'):validate_weather(f,pd.Timestamp('2026-01-24T15:00Z'))
