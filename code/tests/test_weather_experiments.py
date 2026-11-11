import numpy as np
import pandas as pd
import pytest
from powerforecast.weather_experiments import prepare_weather_frame,TEMPS,SITES

def test_missing_or_late_site_weather_is_rejected():
    base=pd.DataFrame({"delivery_date":[pd.Timestamp("2025-02-02")],
                       "delivery_start_utc":[pd.Timestamp("2025-02-02T06:00Z")],
                       "issue_at_utc":[pd.Timestamp("2025-02-01T15:00Z")]})
    rows=[]
    for site in SITES:
        rows.append({"delivery_date":"2025-02-02","delivery_start_utc":"2025-02-02T06:00Z","issue_at_utc":"2025-02-01T15:00Z",
                     "published_at_utc":"2025-02-01T09:00Z","available_at_utc":"2025-02-01T09:00Z","location":site,
                     "feature":"temperature_forecast_c","value":20,"kind":"forecast","source":"synthetic test fixture","version":"1"})
    vintages=pd.DataFrame(rows)
    frame,_=prepare_weather_frame(base,vintages)
    assert frame[TEMPS].eq(20).all().all()
    with pytest.raises(ValueError,match="Missing information"):
        prepare_weather_frame(base,vintages.iloc[:-1])
    vintages.loc[0,"available_at_utc"]="2025-02-01T16:00Z"
    with pytest.raises(ValueError,match="Missing information"):
        prepare_weather_frame(base,vintages)
