"""Source normalization and unconditional-premium denominators."""
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
import pytest
from powerforecast.trading_latest import complete_hourly,premium_statistics,history_from_prices,read_original_da,read_original_rt


def test_incomplete_rt_hour_is_excluded_not_averaged_or_filled():
    index=pd.date_range('2026-12-01T12:00Z',periods=8,freq='15min')
    prices=pd.Series(np.arange(8.),index=index).drop(index[6])
    result=complete_hourly(prices)
    assert len(result)==1 and result.iloc[0]==1.5


def test_annual_premium_uses_all_observations_not_selected_winning_trades():
    index=pd.date_range('2025-08-01T11:00Z',periods=16,freq='h')
    rt=pd.Series([10.]*15+[110.],index=index);da=pd.Series(12.,index=index)
    annual,monthly=premium_statistics(rt,da)
    peak=annual.loc[annual.scope.eq('peak_HE07_22')].iloc[0]
    assert peak.hours==16 and peak.fraction_hours_da_higher==15/16
    assert peak.mean_da_minus_rt<0  # High winning frequency can coexist with a discount.


def test_incomplete_peak_block_cannot_enter_sizing_history():
    index=pd.date_range('2025-08-01T11:00Z',periods=16,freq='h')
    rt=pd.Series(10.,index=index);da=pd.Series(12.,index=index)
    assert len(history_from_prices(rt,da))==1
    assert history_from_prices(rt.iloc[:-1],da).empty
    assert history_from_prices(rt,da).available_at_utc.iloc[0]==pd.Timestamp('2025-08-02T14:00Z')


def test_original_da_repeated_hour_flags_remain_distinct(tmp_path):
    path=tmp_path/'da.zip'
    with ZipFile(path,'w') as z:z.writestr('prices.csv','DeliveryDate,HourEnding,SettlementPoint,SettlementPointPrice,DSTFlag\n11/01/2026,02:00,HB_NORTH,10,N\n11/01/2026,02:00,HB_NORTH,20,Y\n')
    rows=read_original_da(path,{})
    assert len(rows)==2 and rows.delivery_start_utc.nunique()==2


def test_original_rt_cannot_publish_its_label_before_interval_end(tmp_path):
    path=tmp_path/'rt.zip'
    with ZipFile(path,'w') as z:z.writestr('prices.csv','DeliveryDate,DeliveryHour,DeliveryInterval,DSTFlag,SettlementPointName,SettlementPointPrice\n12/01/2026,07,1,N,HB_NORTH,10\n')
    with pytest.raises(ValueError,match='before delivery ended'):
        read_original_rt(path,{'PublishDate':'2026-12-01T12:00:00Z'})
