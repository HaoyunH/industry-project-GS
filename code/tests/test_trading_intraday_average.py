import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_intraday_average import snapshots
from powerforecast.trading_walkforward import before_operating_year


def test_year_boundary_uses_texas_operating_day():
    ix=pd.date_range('2026-01-01T00:00Z',periods=8,freq='h')
    result=before_operating_year(pd.Series(np.arange(8),index=ix),2026)
    assert len(result)==6
    assert result.index.max()==pd.Timestamp('2026-01-01T05:00Z')


def test_nowcast_never_sees_unpublished_prices_or_scores_fully_known_index():
    q=pd.date_range('2026-01-02T12:00Z',periods=64,freq='15min')
    actual=np.arange(64,dtype=float);base=np.ones(64)*30
    a=snapshots(base,actual,q,15,coefficient=.5)
    assert len(a)==63
    assert a[0]['known_quarters']==1
    assert a[0]['issue_at_utc']==q[0]+pd.Timedelta(minutes=30)
    actual[1:]+=10000
    b=snapshots(base,actual,q,15,coefficient=.5)
    assert a[0]['revised_average']==b[0]['revised_average']
    assert a[0]['target_final_average']!=b[0]['target_final_average']


def test_invalid_early_settlement_publication_is_rejected():
    q=pd.date_range('2026-01-02T12:00Z',periods=64,freq='15min')
    publication=pd.Series(q,index=q)
    with pytest.raises(ValueError,match='before interval'):
        snapshots(np.ones(64),np.ones(64),q,15,pub=publication)
