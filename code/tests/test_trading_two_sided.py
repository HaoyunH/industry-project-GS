import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_two_sided import combine_orders
from powerforecast.trading_sizing import size_replay
from test_trading_sizing import orders,history


def candidates():
    b=orders(3);s=orders(3)
    for day,g in b.groupby('delivery_date'):
        first=day==b.delivery_date.min()
        b.loc[g.index,'order_mw']=1. if first else 0.
        b.loc[g.index,'filled_mw']=1. if first else 0.
        b.loc[g.index,'predicted_spread']=10. if first else -12.
        s.loc[g.index,'order_mw']=0. if first else -1.
        s.loc[g.index,'filled_mw']=0. if first else -1.
        s.loc[g.index,'predicted_spread']=10. if first else -12.
    return b,s


def test_direction_is_selected_from_submitted_signals_not_future_prices_or_fills():
    b,s=candidates();original=combine_orders(b,s)
    for f in [b,s]:f['filled_mw']=0.;f['rt_price_usd_mwh']=1e6;f['da_actual']=-1e6
    changed=combine_orders(b,s)
    np.testing.assert_array_equal(original.order_mw,changed.order_mw)
    np.testing.assert_array_equal(original.decision_side,changed.decision_side)


def test_opposite_day_signals_fail_closed():
    b,s=candidates();s.loc[:15,'order_mw']=-1.
    with pytest.raises(ValueError,match='Opposite'):combine_orders(b,s)


def test_auto_account_reserves_cash_across_direction_changes():
    b,s=candidates();combined=combine_orders(b,s)
    _,d=size_replay(combined,history(),'constant_1mw','auto',0.,100.,capital=100000.)
    assert list(d.side)==['buy','sell','sell']
    assert d.previous_reserved_stress.iloc[1]>0
    assert d.cash_before_order.iloc[1]==100000.
    assert (d.previous_reserved_stress+d.submitted_stress<=.1*d.cash_before_order+1e-7).all()


def test_auto_direction_must_match_actual_submitted_sign():
    b,s=candidates();combined=combine_orders(b,s);combined['decision_side']='buy'
    with pytest.raises(ValueError,match='sign'):size_replay(combined,history(),'constant_1mw','auto',0.,100.)
