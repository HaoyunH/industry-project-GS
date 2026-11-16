import pandas as pd

from powerforecast.paper_rt15_historical_hubs import event_cohorts
from powerforecast.paper_rt15_reserve_tail import complete_events


def test_episode_is_excluded_when_an_interior_quarter_is_missing():
    index = pd.date_range("2015-01-01", periods=9, freq="15min", tz="UTC")
    events = event_cohorts(pd.Series([40, 240, 240, 290, 100, 100, 100, 100, 100], index=index))
    assert len(complete_events(events, index)) == 3
    assert complete_events(events, index.delete(2)).empty
