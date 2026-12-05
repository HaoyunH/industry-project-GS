import numpy as np
import pandas as pd
from powerforecast.trading_sizing import prior_risk,desired_mw,size_replay


def history():
    d=pd.date_range('2024-01-01',periods=100)
    return pd.DataFrame(dict(delivery_date=d,rt_minus_da_block=np.sin(np.arange(100))*100.,
        available_at_utc=pd.DatetimeIndex(d+pd.Timedelta(days=1,hours=9)).tz_localize('America/Chicago').tz_convert('UTC')))


def orders(days=3):
    rows=[]
    for day in pd.date_range('2024-03-01',periods=days):
        issue=(day-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
        for hour in range(7,23):
            delivery=(day+pd.Timedelta(hours=hour-1)).tz_localize('America/Chicago').tz_convert('UTC')
            rows.append(dict(delivery_date=day,hour_ending=hour,issue_at_utc=issue,
                delivery_start_utc=delivery,order_mw=-1.,filled_mw=-1.,limit_usd_mwh=36.,
                predicted_spread=-12.,da_actual=40.,rt_price_usd_mwh=30.))
    return pd.DataFrame(rows)


def test_risk_history_never_reads_future_block_outcomes():
    h=history();issue=pd.Timestamp('2024-02-29T15:00Z')
    a=prior_risk(h,issue,'sell')
    h.loc[h.available_at_utc>issue,'rt_minus_da_block']=1e10
    assert prior_risk(h,issue,'sell')==a
    assert a['risk_latest_available_at_utc']<=issue


def test_inverse_volatility_and_variance_reduce_size():
    r=dict(volatility=100.,second_moment=10000.,empirical_es95=200.)
    stressed=dict(r,volatility=200.,second_moment=40000.)
    assert desired_mw('inverse_volatility',r,100.,100.,100000.)==1.
    assert desired_mw('inverse_volatility',stressed,100.,100.,100000.)==.5
    assert desired_mw('inverse_variance',stressed,100.,100.,100000.)==.25


def test_future_outcomes_do_not_change_orders_before_cash_settlement():
    o=orders();h=history()
    a,da=size_replay(o,h,'inverse_volatility','sell',5.,100.)
    o.loc[o.delivery_date.eq(o.delivery_date.min()),'rt_price_usd_mwh']=5000.
    b,db=size_replay(o,h,'inverse_volatility','sell',5.,100.)
    np.testing.assert_array_equal(a.sized_order_mw,b.sized_order_mw)
    np.testing.assert_array_equal(da.cash_before_order,db.cash_before_order)
    assert da.net_pnl.sum()!=db.net_pnl.sum()


def test_total_reserve_and_daily_stress_limits():
    _,d=size_replay(orders(8),history(),'empirical_tail_budget','sell',5.,100.,capital=100000.)
    assert (d.submitted_stress<=.02*d.cash_before_order+1e-7).all()
    assert (d.previous_reserved_stress+d.submitted_stress<=.1*d.cash_before_order+1e-7).all()
    # The reserve cannot be recycled until the assumed delayed cash settlement.
    assert d.previous_reserved_stress.iloc[1]>0
    assert d.cash_before_order.iloc[1]==100000.


def test_integer_granularity_blocks_small_capital_not_rounds_up():
    _,d=size_replay(orders(),history(),'constant_1mw','sell',5.,100.,capital=100000.,granularity=1.)
    assert d.submitted_mw.sum()==0.
    _,fractional=size_replay(orders(),history(),'constant_1mw','sell',5.,100.,capital=100000.,granularity=.01)
    assert 0<fractional.submitted_mw.max()<1.


def test_cost_does_not_change_initial_sizing_decision():
    _,a=size_replay(orders(),history(),'inverse_volatility','sell',5.,100.,cost=1.)
    _,b=size_replay(orders(),history(),'inverse_volatility','sell',5.,100.,cost=5.)
    np.testing.assert_array_equal(a.submitted_mw,b.submitted_mw)
    assert a.net_pnl.sum()>b.net_pnl.sum()
