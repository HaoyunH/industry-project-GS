import pandas as pd
import pytest
from powerforecast.availability import select_vintages,forecast_net_load

def frames():
    r=pd.DataFrame([dict(delivery_start_utc='2025-01-02T00:00:00Z',issue_at_utc='2025-01-01T15:00:00Z',feature='load',location='ERCOT')])
    v=pd.DataFrame([dict(delivery_start_utc='2025-01-02T00:00:00Z',published_at_utc=t,available_at_utc=t,feature='load',location='ERCOT',value=value,kind='forecast',source='fixture',version=str(value)) for t,value in [('2025-01-01T14:00:00Z',10),('2025-01-01T16:00:00Z',999)]])
    return r,v

def test_post_issue_forecast_cannot_enter():
    r,v=frames()
    assert select_vintages(r,v).value.iloc[0]==10

def test_missing_preissue_vintage_fails():
    r,v=frames()
    with pytest.raises(ValueError,match='Missing information'):
        select_vintages(r,v.iloc[1:])

def test_future_actual_is_not_a_forecast():
    r,v=frames()
    v['kind']='actual'
    with pytest.raises(ValueError,match='Realized'):
        select_vintages(r,v)

def test_naive_time_rejected():
    r,v=frames()
    r['issue_at_utc']='2025-01-01 15:00:00'
    with pytest.raises(ValueError,match='Naive'):
        select_vintages(r,v)

def test_tied_revisions_rejected():
    r,v=frames()
    with pytest.raises(ValueError,match='Ambiguous'):
        select_vintages(r,pd.concat([v,v.iloc[:1]]))

def test_incomplete_netload_does_not_substitute_actuals():
    with pytest.raises(ValueError,match='Missing forecast'):
        forecast_net_load(pd.DataFrame({'actual_load':[1]}))
