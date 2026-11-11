from datetime import datetime
import numpy as np
import pandas as pd
import pytest
from powerforecast.prospective import interval_map
from powerforecast.load_clean import normalize_frame
from powerforecast.benchmark import model_predict,score

def test_native_mixed_excel_datetime_keeps_correct_day_and_hour():
    d=pd.DataFrame({'Hour Ending':['12/01/2022 24:00',datetime(2022,12,2,1)],'ERCOT':[40000,41000]})
    out=normalize_frame(d,'fixture')
    assert out.delivery_date.tolist()==['2022-12-01','2022-12-02']
    assert out.hour_ending.tolist()==[24,1]

def test_dst_grid_keeps_23_and_25_distinct_hours():
    spring=interval_map('2025-03-09')
    fall=interval_map('2025-11-02')
    assert len(spring)==23 and (3,False) not in spring
    assert len(fall)==25
    assert fall[(2,True)]-fall[(2,False)]==pd.Timedelta(hours=1)

@pytest.mark.parametrize('name',['weekday_hour_median','fourier_ridge','lightgbm_q0.5'])
def test_new_models_cannot_read_evaluation_targets(name):
    dates=pd.date_range('2021-01-01','2024-12-31',freq='D')
    d=pd.DataFrame({'delivery_date':dates,'hour_ending':1,'hour':'1','month':dates.month.astype(str),
                    'weekday':dates.dayofweek.astype(str),'target':40+np.sin(np.arange(len(dates))/20)})
    train=d[d.delivery_date.lt('2024-01-01')]
    test=d[d.delivery_date.ge('2024-01-01')].copy()
    original=model_predict(name,train,test)
    test['target']=9999999
    changed=model_predict(name,train,test)
    np.testing.assert_allclose(original,changed)

def test_score_rejects_missing_forecasts():
    with pytest.raises(ValueError,match='finite'):
        score(np.array([1.,2.]),np.array([1.,np.nan]))
