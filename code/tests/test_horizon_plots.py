import numpy as np
import pandas as pd
import pytest
from powerforecast.horizon_plots import window_frame

def fixture(start,end):
    index=pd.date_range(pd.Timestamp(start,tz="America/Chicago"),pd.Timestamp(end,tz="America/Chicago"),freq="h",inclusive="left").tz_convert("UTC")
    return pd.DataFrame({"delivery_start_utc":index,"model":"m","actual":np.arange(len(index)),"prediction":np.arange(len(index))+1})

@pytest.mark.parametrize("start,end,hours",[("2025-02-03","2025-02-10",168),("2025-03-03","2025-03-10",167),("2025-10-27","2025-11-03",169),("2025-11-01","2025-12-01",721)])
def test_physical_hours_and_alignment(start,end,hours):
    data=fixture(start,end).sample(frac=1,random_state=4)
    result=window_frame(data,start,end,["m"])
    assert len(result)==hours
    assert result.elapsed_hour.tolist()==list(range(hours))
    assert result.actual_usd_mwh.tolist()==list(range(hours))
    assert (result.prediction_m-result.actual_usd_mwh).eq(1).all()
    if hours in (169,721):
        repeated=result.delivery_local.str.startswith("2025-11-02 01:")
        assert repeated.sum()==2
        assert result.loc[repeated,"delivery_local"].nunique()==2

def test_missing_and_duplicate_hours_rejected():
    data=fixture("2025-02-03","2025-02-10")
    with pytest.raises(ValueError,match="Incomplete"):
        window_frame(data.iloc[1:],"2025-02-03","2025-02-10",["m"])
    with pytest.raises(ValueError,match="Duplicate"):
        window_frame(pd.concat([data,data.iloc[:1]]),"2025-02-03","2025-02-10",["m"])
