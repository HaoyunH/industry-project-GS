import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_contract_path import valuation_arrays, revised_value


def test_future_prices_cannot_change_current_contract_estimate():
    q=pd.date_range('2026-01-02T12:00Z',periods=64,freq='15min')
    available=q+pd.Timedelta(minutes=30)
    clocks=pd.DatetimeIndex([q[0],available[0]])
    actual=np.arange(64,dtype=float)
    base=np.full(64,30.)
    first=valuation_arrays(base,actual,q,available,clocks)
    changed=actual.copy();changed[1:]+=10000
    second=valuation_arrays(base,changed,q,available,clocks)
    assert first['count'].tolist()==[0,1]
    assert revised_value(first,.5,4)[0]==30
    np.testing.assert_allclose(revised_value(first,.5,4),revised_value(second,.5,4))
    assert first['final']!=second['final']


def test_fully_known_value_is_mechanical_settlement_average():
    q=pd.date_range('2026-01-02T12:00Z',periods=64,freq='15min')
    actual=np.arange(64,dtype=float)
    a=valuation_arrays(np.ones(64)*100,actual,q,q+pd.Timedelta(minutes=30),
                       pd.DatetimeIndex([q[-1]+pd.Timedelta(minutes=30)]))
    assert a['count'][0]==64
    assert revised_value(a,1.,4)[0]==actual.mean()


def test_early_publication_is_rejected():
    q=pd.date_range('2026-01-02T12:00Z',periods=64,freq='15min')
    with pytest.raises(ValueError,match='before delivery'):
        valuation_arrays(np.ones(64),np.ones(64),q,q,pd.DatetimeIndex([q[0]]))
