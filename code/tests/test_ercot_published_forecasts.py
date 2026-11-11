import pandas as pd
import pytest
from powerforecast.ercot_published_forecasts import normalize_frame
from powerforecast.availability import select_vintages

def wind(day='11/01/2026'):
    return pd.DataFrame({'DELIVERY_DATE':[day]*2,'HOUR_ENDING':[2,2],
                         'DSTFlag':['N','Y'],'STWPF_SYSTEM_WIDE':[100.,110.],
                         'SYSTEM_WIDE_GEN':[999999.,999999.]})

def parse(f,product='NP4-732-CD'):
    return normalize_frame(f,product,'2026-10-31T12:00Z','2026-10-31T12:10Z','sha','public sample')

def test_repeated_hours_remain_distinct_and_actual_gen_is_not_used():
    a=parse(wind());assert a.delivery_start_utc.is_unique
    assert list(a.delivery_start_utc.dt.hour)==[6,7]
    assert list(a.value)==[100,110]
    assert a.quantity_definition.eq('uncurtailed_power_potential_mw').all()

def test_actual_column_cannot_replace_missing_forecast():
    with pytest.raises(ValueError,match='Missing forecast'):parse(wind().drop(columns='STWPF_SYSTEM_WIDE'))

def test_nonexistent_spring_hour_is_rejected():
    f=wind('03/08/2026').iloc[:1].copy();f['HOUR_ENDING']=3
    with pytest.raises(ValueError,match='Nonexistent'):parse(f)

def test_load_requires_one_in_use_model_per_hour():
    f=pd.DataFrame({'DeliveryDate':['11/02/2026']*2,'HourEnding':['1:00']*2,
       'DSTFlag':['N']*2,'Model':['A','B'],'InUseFlag':['Y','N'],'SystemTotal':[50000,60000]})
    assert parse(f,'NP3-565-CD').value.iloc[0]==50000
    f['InUseFlag']='Y'
    with pytest.raises(ValueError,match='Ambiguous'):parse(f,'NP3-565-CD')

def test_retrieval_is_conservative_and_later_capture_is_not_backdated():
    v=parse(wind());req=v[['delivery_start_utc','feature','location']].copy()
    req['issue_at_utc']=pd.Timestamp('2026-10-31T12:05Z')
    with pytest.raises(ValueError,match='Missing information'):select_vintages(req,v)
    req['issue_at_utc']=pd.Timestamp('2026-10-31T12:11Z')
    assert len(select_vintages(req,v))==2
    assert not v.historical_vintage_certified.any()

def test_naive_publication_and_unknown_dst_are_rejected():
    with pytest.raises(ValueError,match='offset'):normalize_frame(wind(),'NP4-732-CD','2026-10-31','2026-10-31T12:10Z','a','b')
    f=wind();f['DSTFlag']='?'
    with pytest.raises(ValueError,match='DST'):parse(f)
