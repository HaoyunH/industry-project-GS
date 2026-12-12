from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'output/rl_vendor'))
pytest.importorskip('gymnasium')
import numpy as np,pandas as pd
from powerforecast.trading_rl import AuctionEnv,ACTIONS
from powerforecast.trading_quote_account import account_replay


def fixture():
    days=pd.date_range('2025-01-01',periods=4)
    issues=(days-pd.Timedelta(days=1)+pd.Timedelta(hours=9)).tz_localize('America/Chicago').tz_convert('UTC')
    return dict(days=days.to_numpy(),issues=issues.to_numpy(),anchor=np.full((4,16),30.),da=np.full((4,16),40.),rt=np.full((4,16),20.))


def test_unpublished_outcomes_do_not_change_state_or_immediate_reward():
    a=fixture();b=fixture();b['rt'][0]+=8000;b['da'][0]-=200
    e=AuctionEnv(a,np.zeros((4,2)));f=AuctionEnv(b,np.zeros((4,2)))
    oa,_=e.reset();ob,_=f.reset();np.testing.assert_array_equal(oa,ob)
    oa,ra,*_=e.step(ACTIONS.index(('sell',5.)));ob,rb,*_=f.step(ACTIONS.index(('sell',5.)))
    np.testing.assert_array_equal(oa,ob);assert ra==rb==0
    _,ra,*_=e.step(0);_,rb,*_=f.step(0);assert ra!=rb


def test_delayed_rewards_and_cash_reconcile_to_shared_account():
    data=fixture();env=AuctionEnv(data,np.zeros((4,2)));env.reset();done=False;reward=0.
    while not done:
        _,r,done,_,_=env.step(ACTIONS.index(('sell',5.)));reward+=r
    daily=pd.DataFrame(env.ledger);assert np.isclose(reward*1000,daily.net_pnl.sum())
    assert np.isclose(env.balance,1e7+daily.net_pnl.sum())
    rows=[]
    for i,day in enumerate(pd.to_datetime(data['days'])):
        for h in range(7,23):rows.append(dict(delivery_date=day,issue_at_utc=data['issues'][i],hour_ending=h,
            delivery_start_utc=(day+pd.Timedelta(hours=h-1)).tz_localize('America/Chicago').tz_convert('UTC'),
            order_mw=-1.,filled_mw=-1.,limit_usd_mwh=36.,da_actual=40.,rt_price_usd_mwh=20.))
    _,reference=account_replay(pd.DataFrame(rows));np.testing.assert_allclose(reference.net_pnl,daily.net_pnl)
    np.testing.assert_allclose(reference.submitted_stress,daily.submitted_stress)


def test_hold_never_creates_positions_or_profit():
    env=AuctionEnv(fixture(),np.zeros((4,2)));done=False;reward=0.
    while not done:
        _,r,done,_,_=env.step(0);reward+=r
    assert reward==0 and env.balance==1e7 and all(x['filled_mwh']==0 for x in env.ledger)
