import numpy as np
import pandas as pd
from powerforecast.trading_capital import capital_bounds


def fixture(pnl=(0.,0.,0.),stress=2000.):
    days=pd.date_range('2025-01-02',periods=len(pnl));issues=(days-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    return pd.DataFrame(dict(delivery_date=days,issue_at_utc=issues,net_pnl=pnl,submitted_mw=1.,submitted_stress=stress))


def test_daily_risk_budget_drives_fifty_times_unit_stress():
    a=capital_bounds(fixture());assert np.isclose(a.all_current_rules.max(),100000.)
    assert np.isclose(a.pending_10pct.max(),60000.)


def test_unreceived_profit_cannot_fund_an_earlier_decision():
    d=fixture(pnl=(10000.,0.,0.));a=capital_bounds(d,delay_days=1,cash_hour=9)
    assert a.settled_pnl.iloc[0]==a.settled_pnl.iloc[1]==0
    assert a.settled_pnl.iloc[2]==10000.


def test_drawdown_stop_requires_capital_after_published_loss():
    a=capital_bounds(fixture(pnl=(-200.,0.,0.),stress=1.),delay_days=1,cash_hour=9)
    assert np.isclose(a.drawdown_10pct.max(),2000.)
    assert np.isclose(a.all_current_rules.max(),2000.)
