"""Verify forecast ramps use only the original in-use model for the target quarter."""
import pandas as pd
import pytest

from powerforecast.rt15_renewable_ramps import REGIONS, latest_five_minute


def test_wind_ramp_requires_all_three_target_intervals_and_preissue_publication():
    issue = pd.Timestamp("2026-11-12T03:45Z")
    rows = []
    for i, end in enumerate(("11/11/2026 21:50", "11/11/2026 21:55", "11/11/2026 22:00")):
        for region in ("SYSTEM_TOTAL", *REGIONS["wind_forecast"]):
            rows.append((end, "N", region, 1000 + 100*i, "Y"))
            rows.append((end, "N", region, 10000, "N"))
    raw = pd.DataFrame(rows, columns=["IntervalEnding", "DSTFlag", "Region", "Value", "InUseFlag"])
    doc = {"posted": issue-pd.Timedelta(minutes=3)}
    row, = latest_five_minute([issue], raw, doc, "wind_forecast")
    assert row["wind_forecast_level_gw"] == pytest.approx(1.1)
    assert row["wind_forecast_ramp_gw"] == pytest.approx(.2)
    raw = raw.loc[raw.IntervalEnding.ne("11/11/2026 22:00")]
    assert latest_five_minute([issue], raw, doc, "wind_forecast") == []
    with pytest.raises(ValueError, match="pre-issue"):
        latest_five_minute([issue], raw, {"posted": issue+pd.Timedelta(minutes=1)}, "wind_forecast")
