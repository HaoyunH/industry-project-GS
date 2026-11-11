import pandas as pd
import pytest
from powerforecast.gas_vintages import parse_vintage

def test_vintage_label_and_latest_known_value_are_required():
    date,value=parse_vintage(b"observation_date,DHHNGSP_20240115\n2024-01-08,2.72\n2024-01-09,3.25\n2024-01-10,\n","2024-01-15")
    assert date==pd.Timestamp("2024-01-09") and value==3.25
    with pytest.raises(ValueError,match="requested vintage"):
        parse_vintage(b"observation_date,DHHNGSP_20250115\n2024-01-09,3.25\n","2024-01-15")

def test_future_observation_and_stale_quote_fail_closed():
    with pytest.raises(ValueError,match="future observation"):
        parse_vintage(b"observation_date,DHHNGSP_20240115\n2024-01-16,3.25\n","2024-01-15")
    with pytest.raises(ValueError,match="stale vintage"):
        parse_vintage(b"observation_date,DHHNGSP_20240115\n2023-11-01,3.25\n","2024-01-15")
