import numpy as np
import pandas as pd
from powerforecast.trading_funding import minimum_funding,check_account


def days(pnl=(0.,0.),pre=100.,cleared=50.):
    dates=pd.date_range('2025-01-02',periods=len(pnl));issues=(dates-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    return pd.DataFrame(dict(delivery_date=dates,issue_at_utc=issues,active=True,preclear_reserve=pre,cleared_reserve=cleared,net_pnl=pnl))


def test_no_percentage_multiplier_and_release_of_uncleared_collateral():
    d=days();old,_=minimum_funding(d);new,_=minimum_funding(d,release_unfilled=True)
    assert old==200. and new==150.
    assert check_account(d,150.,release_unfilled=True)[0]
    assert not check_account(d,149.,release_unfilled=True)[0]


def test_future_profits_cannot_fund_earlier_orders():
    needed,a=minimum_funding(days(pnl=(1000.,0.),pre=100.,cleared=100.))
    assert needed==200.
    assert a[a.event.eq('submit')].cumulative_received_pnl.eq(0).all()


def test_final_unpaid_loss_is_included_even_after_last_order():
    needed,a=minimum_funding(days(pnl=(-50.,),pre=0.,cleared=0.))
    assert needed==50.
    assert a.event.iloc[-1]=='cash_and_release'
    assert a.cumulative_received_pnl.iloc[-1]==-50.
