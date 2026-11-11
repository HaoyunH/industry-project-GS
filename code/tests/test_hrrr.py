import numpy as np
import pandas as pd
import pytest
from numcodecs import Blosc
from powerforecast.hrrr import decode_chunk,historical_availability,prefix_for,decision_time

def test_forecast_chunk_decoder_obeys_declared_precision_and_dimensions():
    value=np.arange(12,dtype="<f4").reshape(2,2,3)
    codec=Blosc(cname="lz4",clevel=5,shuffle=1)
    meta={"zarr_format":2,"filters":None,"order":"C","dtype":"<f4","chunks":[2,2,3],"compressor":codec.get_config()}
    np.testing.assert_array_equal(decode_chunk(codec.encode(value),meta),value)
    with pytest.raises(ValueError,match="length"):
        decode_chunk(codec.encode(value.ravel()[:4]),meta)
    meta["compressor"]={"id":"pickle"}
    with pytest.raises(ValueError,match="codec"):
        decode_chunk(b"anything",meta)

def test_archive_version_after_issue_is_rejected_even_for_early_model_cycle():
    cycle=pd.Timestamp("2025-02-01T06:00Z")
    issue=pd.Timestamp("2025-02-01T15:00Z")
    early=[{"last_modified_utc":"2025-02-01T08:00Z"}]
    assert historical_availability(early,cycle,issue)==pd.Timestamp("2025-02-01T09:00Z")
    late=early+[{"last_modified_utc":"2025-02-01T16:00Z"}]
    with pytest.raises(ValueError,match="before issue"):
        historical_availability(late,cycle,issue)

@pytest.mark.parametrize("delivery,expected",[("2025-03-10","2025-03-09T14:00Z"),("2025-11-03","2025-11-02T15:00Z")])
def test_issue_is_nine_local_clock_hours_on_dst_transition_days(delivery,expected):
    assert decision_time(delivery)==pd.Timestamp(expected)
    cycle,key=prefix_for(delivery)
    assert cycle.hour==6 and "_06z_fcst.zarr" in key


def test_collection_progress_and_rejected_days_survive_parallel_completion(tmp_path,monkeypatch):
    import json
    from powerforecast import hrrr
    monkeypatch.setattr(hrrr,"ROOT",tmp_path)
    monkeypatch.setattr(hrrr,"DATA",tmp_path/"data")
    (tmp_path/"reports").mkdir()
    monkeypatch.setattr(hrrr,"grid_for",lambda day:{"sites":{}})
    def collect(day,grid):
        if day.day==1:
            raise ValueError("late source version")
        part=tmp_path/"data/processed/hrrr_daily"
        part.mkdir(parents=True,exist_ok=True)
        pd.DataFrame({"delivery_start_utc":[pd.Timestamp("2021-01-02T06:00Z")],
                      "issue_at_utc":[pd.Timestamp("2021-01-01T15:00Z")],"location":["synthetic-test-only"]}).to_parquet(part/"2021-01-02.parquet",index=False)
    monkeypatch.setattr(hrrr,"collect_day",collect)
    result=hrrr.collect_hrrr("2021-01-01","2021-01-02",workers=2)
    job=json.loads((tmp_path/"reports/hrrr_collection_job.json").read_text())
    assert result["status"]=="partial_rejected_days"
    assert result["total_saved_rows"]==1
    assert job["checked_days"]==2 and job["rejected_days"]==1
