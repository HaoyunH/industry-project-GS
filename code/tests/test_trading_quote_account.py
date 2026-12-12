import numpy as np
from powerforecast.trading_quote_account import account_replay
from powerforecast.trading_sizing import size_replay
from test_trading_sizing import orders,history


def test_fast_directional_account_matches_reference():
    f=orders(12)
    f.loc[f.delivery_date.eq(f.delivery_date.min()),'rt_price_usd_mwh']=100.
    a,da=account_replay(f,capital=10000000.,stress_high=9000.,granularity=1.)
    b,db=size_replay(f,history(),'constant_1mw','sell',0.,100.,capital=10000000.,rt_stress_high=9000.,granularity=1.)
    np.testing.assert_allclose(a.sized_filled_mw,b.sized_filled_mw)
    np.testing.assert_allclose(da.net_pnl,db.net_pnl)
    np.testing.assert_allclose(da.cash_before_order,db.cash_before_order)
    np.testing.assert_allclose(da.submitted_stress,db.submitted_stress)


def test_symmetric_reserves_do_not_use_future_fills_and_size_is_integer():
    f=orders(4);f['buy_limit']=25.;f['sell_limit']=35.
    a,da=account_replay(f,symmetric=True)
    f['da_actual']=0.;f['rt_price_usd_mwh']=10000.
    b,db=account_replay(f,symmetric=True)
    np.testing.assert_array_equal(da.submitted_mw,db.submitted_mw)
    assert da.submitted_mw.eq(da.submitted_mw.round()).all()
    assert (da.submitted_stress+da.previous_reserved_stress<=.1*da.cash_before_order+1e-7).all()
    assert a.sized_filled_mw.lt(0).any() and b.sized_filled_mw.gt(0).any()
